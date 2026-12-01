"""Regression checks for full-input Qwen embeddings and mixed-length pooling."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import torch

from utils.qwen_embedding import create_qwen3_embedder, last_token_pool


class QwenEmbeddingTest(unittest.TestCase):
    def test_last_real_token_for_both_padding_sides(self):
        hidden = torch.arange(24).reshape(3, 4, 2).float()
        mask = torch.tensor([[0, 0, 1, 1], [1, 1, 0, 0], [1, 1, 1, 1]])
        torch.testing.assert_close(last_token_pool(hidden, mask),
                                   torch.stack([hidden[0, 3], hidden[1, 1], hidden[2, 3]]))

    def test_empty_token_sequence_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'empty token'):
            last_token_pool(torch.zeros(1, 3, 2), torch.zeros(1, 3, dtype=torch.long))

    def test_overflow_rejected_before_model_forward(self):
        tokenizer = MagicMock(return_value={'input_ids': torch.ones(1, 5, dtype=torch.long),
                                            'attention_mask': torch.ones(1, 5, dtype=torch.long)})
        model = MagicMock()
        model.config = SimpleNamespace(hidden_size=2, max_position_embeddings=10)
        model.to.return_value = model
        model.eval.return_value = model
        with tempfile.TemporaryDirectory() as folder, \
                patch('utils.qwen_embedding.AutoTokenizer.from_pretrained', return_value=tokenizer), \
                patch('utils.qwen_embedding.AutoModel.from_pretrained', return_value=model):
            encode, dimension = create_qwen3_embedder(folder, dimension=2, max_length=4)
            self.assertEqual(dimension, 2)
            with self.assertRaisesRegex(ValueError, 'no text was truncated'):
                encode(['long request'])
            self.assertFalse(tokenizer.call_args.kwargs['truncation'])
            model.assert_not_called()

    def test_mixed_batch_returns_normalized_last_token(self):
        tokenizer = MagicMock(return_value={'input_ids': torch.tensor([[0, 5, 6], [7, 8, 9]]),
                                            'attention_mask': torch.tensor([[0, 1, 1], [1, 1, 1]])})
        model = MagicMock()
        model.config = SimpleNamespace(hidden_size=2, max_position_embeddings=10)
        model.to.return_value = model
        model.eval.return_value = model
        model.return_value = SimpleNamespace(last_hidden_state=torch.tensor([
            [[99., 99.], [1., 0.], [0., 2.]], [[1., 0.], [0., 1.], [3., 4.]]]))
        with tempfile.TemporaryDirectory() as folder, \
                patch('utils.qwen_embedding.AutoTokenizer.from_pretrained', return_value=tokenizer), \
                patch('utils.qwen_embedding.AutoModel.from_pretrained', return_value=model):
            encode, _ = create_qwen3_embedder(folder, dimension=2, max_length=10)
            torch.testing.assert_close(encode(['short', 'long']), torch.tensor([[0., 1.], [.6, .8]]))

    def test_chunking_preserves_every_token_and_weights_partial_last_chunk(self):
        ids = torch.arange(1, 11).unsqueeze(0)
        tokenizer = MagicMock(return_value={'input_ids': ids, 'attention_mask': torch.ones_like(ids)})
        model = MagicMock()
        model.config = SimpleNamespace(hidden_size=2, max_position_embeddings=4)
        model.to.return_value = model
        model.eval.return_value = model
        seen = []
        def forward(input_ids, attention_mask, use_cache):
            seen.append(input_ids.clone())
            direction = [1., 0.] if input_ids[0, -1] <= 8 else [0., 1.]
            return SimpleNamespace(last_hidden_state=torch.tensor(direction).expand(1, input_ids.shape[1], 2))
        model.side_effect = forward
        with tempfile.TemporaryDirectory() as folder, \
                patch('utils.qwen_embedding.AutoTokenizer.from_pretrained', return_value=tokenizer), \
                patch('utils.qwen_embedding.AutoModel.from_pretrained', return_value=model):
            encode, _ = create_qwen3_embedder(folder, dimension=2, max_length=4, overflow_policy='chunk')
            result = encode(['ten tokens'])
        torch.testing.assert_close(torch.cat(seen, dim=1), ids)
        self.assertEqual([x.shape[1] for x in seen], [4, 4, 2])
        torch.testing.assert_close(result, torch.nn.functional.normalize(torch.tensor([[8., 2.]]), dim=1))


if __name__ == '__main__':
    unittest.main()
