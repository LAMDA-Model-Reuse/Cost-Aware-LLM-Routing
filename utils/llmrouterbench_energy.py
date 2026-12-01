"""Explicit energy-supported LLMRouterBench pools, built from released responses."""
from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / 'configs/model_pools/llmrouterbench_energy'
ENERGY_POOLS = ('energy16', 'energy_measured7')
ENERGY_TASKS = ('aime', 'arenahard', 'gpqa', 'livecodebench', 'livemathbench', 'mmlupro')


class EnergyModelPool:
    """One coefficient catalog and candidate order shared by data, labels and cache."""

    def __init__(self, config, *, circuit_fields=False):
        self.name = config['model_pool']
        if self.name not in ENERGY_POOLS:
            raise ValueError(f'Unknown energy model_pool {self.name!r}; expected {ENERGY_POOLS}')
        self.cost_target = config.get('cost_target', 'energy')
        if self.cost_target not in ('energy', 'carbon', 'usd'):
            raise ValueError('LLMRouterBench cost_target must be energy, carbon or usd')
        self.carbon_intensity = float(config.get('carbon_intensity_gco2e_per_kwh', 400))
        if not np.isfinite(self.carbon_intensity) or self.carbon_intensity <= 0:
            raise ValueError('carbon_intensity_gco2e_per_kwh must be finite and positive')
        self.circuit_fields = circuit_fields
        self.mapping_path = Path(config.get('energy_model_mapping', CATALOG / 'model_mapping.csv'))
        self.profiles_path = Path(config.get('energy_profiles', CATALOG / 'energy_profiles.csv'))
        mapping = pd.read_csv(self.mapping_path)
        profiles = pd.read_csv(self.profiles_path)
        if mapping.benchmark_model_id.duplicated().any() or profiles.energy_profile.duplicated().any():
            raise ValueError('Energy model IDs and profile IDs must be unique')
        if not mapping.match.isin(['same_model', 'proxy']).all():
            raise ValueError('Energy model match must be same_model or proxy')
        if not mapping.energy_profile.isin(profiles.energy_profile).all():
            raise ValueError('An energy mapping refers to an unknown profile')
        mapping = mapping.merge(profiles, on='energy_profile', validate='many_to_one', sort=False)
        direct = mapping.match.eq('same_model')
        if not mapping.loc[direct, 'full_model_id'].str.casefold().equals(
                mapping.loc[direct, 'measurement_model_id'].str.casefold()):
            raise ValueError('A same_model mapping must reference measurements of that exact model ID')
        coefficient = pd.to_numeric(mapping.j_per_output_token, errors='coerce').to_numpy(float)
        if not (np.isfinite(coefficient).all() and (coefficient > 0).all()):
            raise ValueError('J/output-token coefficients must be finite and positive')
        mapping['j_per_output_token'] = coefficient
        if self.name == 'energy_measured7':
            mapping = mapping[mapping.match.eq('same_model')]
        if 'models' in config:
            requested = config['models']
            if (not isinstance(requested, list) or not requested or
                    any(not isinstance(model, str) for model in requested) or len(requested) != len(set(requested))):
                raise ValueError('dataset.models must be a nonempty list of distinct model IDs')
            missing = set(requested) - set(mapping.benchmark_model_id)
            if missing:
                raise ValueError(f'Models without allowed energy profiles in {self.name}: {sorted(missing)}')
            mapping = mapping.set_index('benchmark_model_id').loc[requested].reset_index()
        self.mapping = mapping.reset_index(drop=True)
        self.models = self.mapping.benchmark_model_id.tolist()
        if not self.models:
            raise ValueError('The selected energy model pool is empty')
        self.tasks = config.get('tasks', list(ENERGY_TASKS))
        if (not isinstance(self.tasks, list) or not self.tasks or
                any(not isinstance(t, str) or not re.fullmatch(r'[\w-]+', t) for t in self.tasks) or
                len(set(self.tasks)) != len(self.tasks)):
            raise ValueError('dataset.tasks must be distinct task directory names')
        self.spec = dict(version=2, model_pool=self.name, models=self.models, tasks=self.tasks,
                         cost_target=self.cost_target, circuit_fields=circuit_fields,
                         carbon_intensity_gco2e_per_kwh=self.carbon_intensity,
                         mapping_sha256=hashlib.sha256(self.mapping_path.read_bytes()).hexdigest(),
                         profiles_sha256=hashlib.sha256(self.profiles_path.read_bytes()).hexdigest())
        self.fingerprint = hashlib.sha256(json.dumps(self.spec, sort_keys=True).encode()).hexdigest()[:20]
        self.cache_name = f'llmrouterbench_{self.name}_{self.cost_target}_{self.fingerprint}.pkl'

    @staticmethod
    def _timestamp(path):
        match = re.search(r'(\d{8}_\d{6})\.json$', path.name)
        return (match.group(1) if match else '', str(path))

    @staticmethod
    def _valid(record):
        tokens, score = record.get('completion_tokens'), record.get('score')
        return (isinstance(tokens, (int, float)) and np.isfinite(tokens) and tokens > 0
                and tokens == int(tokens) and isinstance(score, (int, float))
                and np.isfinite(score) and 0 <= score <= 1)

    def build(self, loader, bench_root):
        rows, audits, sources = [], [], []
        for task in self.tasks:
            paths = list((Path(bench_root) / task).rglob('*.json'))
            tables = []
            for model in self.models:
                aliases = {model}
                if model == 'qwen3-235b-a22b-thinking-2507':
                    # Prefer canonical-name results; alias is a fallback, as in the default loader.
                    if not any(p.parent.name == model for p in paths):
                        aliases.add('qwen3-235b-a22b-thinking')
                selected = sorted((p for p in paths if p.parent.name in aliases), key=self._timestamp)
                if not selected:
                    raise FileNotFoundError(f'No released LLMRouterBench results for {task}/{model}')
                table, duplicates = {}, 0
                for path in selected:
                    content = path.read_bytes()
                    records = json.loads(content).get('records')
                    if not isinstance(records, list):
                        raise ValueError(f'Missing records list in {path}')
                    sources.append(dict(path=str(path), sha256=hashlib.sha256(content).hexdigest()))
                    for record in records:
                        text = record.get('origin_query') or record.get('prompt') or ''
                        key = loader._text_alignment_key(str(text))
                        if not key:
                            raise ValueError(f'Empty question in {path}')
                        duplicates += key in table
                        table[key] = record
                tables.append(table)
                audits.append(dict(task=task, model=model, unique_questions=len(table), duplicates=duplicates))
            shared = set.intersection(*(set(t) for t in tables))
            rejected = 0
            for key in sorted(shared):
                records = [table[key] for table in tables]
                # Identical complete-case support for both energy and USD targets.
                if not all(self._valid(record) for record in records):
                    rejected += 1
                    continue
                prompt = loader._normalize_record_text(records[0].get('prompt'))
                if not prompt.strip():
                    raise ValueError(f'Empty encoder prompt in {task}')
                row = dict(sample_id=task+'/'+hashlib.sha256(key.encode()).hexdigest(), prompt=prompt,
                           origin_query=records[0].get('origin_query', ''), eval_name=task)
                for j, (record, profile) in enumerate(zip(records, self.mapping.itertuples())):
                    energy = record['completion_tokens'] * profile.j_per_output_token
                    row.update({f'model_{j}_performance':float(record['score']),
                                f'model_{j}_completion_tokens':int(record['completion_tokens']),
                                f'model_{j}_prompt_tokens':record.get('prompt_tokens', -1),
                                f'model_{j}_cost_usd_original':record.get('cost'),
                                f'model_{j}_response_present':loader._has_meaningful_response(record.get('raw_output'))
                                    or loader._has_meaningful_response(record.get('prediction')),
                                f'model_{j}_energy_j':energy, f'model_{j}_electricity_kwh':energy/3600000,
                                f'model_{j}_carbon_g':energy/3600000*self.carbon_intensity})
                    if self.circuit_fields:
                        target = record.get('ground_truth')
                        if target is not None:
                            if row.get('answer') is not None and row['answer'] != target:
                                raise ValueError(f'Ground-truth mismatch across models in {task}')
                            row['answer'] = target
                        output = record.get('raw_output')
                        row[f'model_{j}_response'] = output if output is not None else (record.get('prediction') or '')
                        row[f'model_{j}_prediction'] = record.get('prediction')
                rows.append(row)
            audits.append(dict(task=task, model='ALL', common_questions=len(shared), excluded_questions=rejected,
                               retained_questions=len(shared)-rejected))
        frame = pd.DataFrame(rows)
        if frame.empty:
            raise ValueError('No complete valid questions for the selected LLMRouterBench model pool')
        if frame.prompt.duplicated().any():
            raise ValueError('Duplicate prompts across tasks require grouped splitting')
        n_models = len(self.models)
        energy = frame[[f'model_{i}_energy_j' for i in range(n_models)]].to_numpy(float)
        energy_scale = float(energy.max())
        if not np.isfinite(energy).all() or not energy_scale > 0:
            raise ValueError('Invalid constructed energy labels')
        carbon_scale = energy_scale / 3600000 * self.carbon_intensity
        if self.cost_target in ('energy', 'carbon'):
            cost_scale = energy_scale if self.cost_target == 'energy' else carbon_scale
            for i in range(n_models):
                # Cancel the uniform positive carbon conversion before division.
                # E/Emax == (k E)/(k Emax); identical floating point labels avoid
                # artificial feasibility changes at exact budget boundaries.
                frame[f'model_{i}_cost'] = energy[:, i] / energy_scale
        else:
            usd_cols = [f'model_{i}_cost_usd_original' for i in range(n_models)]
            usd = frame[usd_cols].to_numpy(float)
            if not np.isfinite(usd).all() or np.any(usd < 0):
                raise ValueError('Selected pool has missing/invalid USD costs; cannot construct a paired USD target')
            frame = loader._repair_costs(frame, n_models)
            frame = loader._normalize_costs_globally(frame, n_models)
            cost_scale = float(frame[[f'model_{i}_cost_usd_effective' for i in range(n_models)]].to_numpy().max())
        metadata = dict(**self.spec, rows=len(frame), energy_scale_j=energy_scale,
                        carbon_scale_gco2e=carbon_scale, cost_scale=cost_scale,
                        cost_units={'energy':'J', 'carbon':'gCO2e', 'usd':'USD'}[self.cost_target],
                        cost_normalization='Divide by the global maximum over this retained dataset',
                        carbon_normalization='Cancel uniform positive carbon intensity: C/Cmax = E/Emax',
                        energy_label='completion_tokens * supplied J/output-token',
                        carbon_label='energy_j / 3600000 * carbon_intensity_gco2e_per_kwh',
                        energy_coefficients=self.mapping.to_dict('records'), audit=audits, sources=sources,
                        missing_usage_policy='Exclude a request if any selected model has invalid score or missing/nonpositive/noninteger output tokens',
                        alignment='Task plus whitespace-normalized origin_query, falling back to prompt',
                        duplicate_policy='Latest released timestamp wins across splits; ties resolved by path',
                        limitations='Estimated GPU energy using supplied workload/hardware coefficients; proxy mappings are explicit')
        frame.attrs['llmrouterbench'] = metadata
        logging.info('[LLMRouterBench] %s/%s: %d models, %d requests, %d tasks',
                     self.name, self.cost_target, n_models, len(frame), len(self.tasks))
        return frame
