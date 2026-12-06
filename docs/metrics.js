/* Scenario-specific definitions, transcribed from the supplied evaluation text.
   Native MathML keeps equations accessible and available without a CDN. */
(() => {
  "use strict";
  const tag = (name, content, attrs = "") => `<${name}${attrs}>${content}</${name}>`;
  const v = x => tag("mi", x), n = x => tag("mn", x), op = x => tag("mo", x);
  const words = x => tag("mtext", x), row = (...xs) => tag("mrow", xs.join(""));
  const sub = (x, y) => tag("msub", x + y), sup = (x, y) => tag("msup", x + y);
  const both = (x, a, b) => tag("msubsup", x + a + b);
  const frac = (a, b) => tag("mfrac", a + b);
  const over = (x, mark) => tag("mover", x + op(mark));
  const hat = x => over(x, "^"), bar = x => over(x, "¯");
  const par = x => row(op("("), x, op(")"));
  const bracket = x => row(op("["), x, op("]"));
  const sum = (x, limit) => tag("munderover", op("∑") + row(v(x), op("="), n(1)) + v(limit));
  const max = lower => tag("munder", op("max") + lower);
  const argmax = lower => tag("munder", row(words("arg"), op("max")) + lower);
  const N = v("N"), K = v("K"), i = v("i"), j = v("j"), b = v("b"), beta = v("β"), alpha = v("α"), lambda = v("λ");
  const ij = row(i, j), ji = sub(j, i), Fi = sub(v("F"), i);
  const cij = sub(v("c"), ij), qhat = sub(hat(v("q")), ij), chat = sub(hat(v("c")), ij);
  const qt = sub(v("q"), row(i, op(","), ji)), ct = sub(v("c"), row(i, op(","), ji));
  const sC = sub(v("s"), v("C"));
  const Unorm = both(v("U"), ij, words("norm"));
  const regretMCR = sub(v("R"), words("MCR")), Rnorm = both(v("R"), words("MCR"), words("norm"));
  const selectedUnorm = both(v("U"), row(i, op(","), ji), words("norm"));
  const avg = expression => row(frac(n(1), N), sum("i", "N"), expression);
  const indicator = expression => row(v("I"), par(expression));
  const positive = expression => sub(par(expression), op("+"));
  const metric = name => v(name);
  const Qoracle = sub(v("Q"), row(words("ACR"), op(","), words("oracle"))), Qbar = sub(bar(v("Q")), words("ACR")), Cbar = sub(bar(v("C")), words("ACR"));
  const equation = (label, body) => `<div class="equation" tabindex="0" role="group" aria-label="${label}"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block">${body}</math></div>`;
  const card = (title, body, wide = false) => `<article class="metric-card${wide ? " wide" : ""}"><h3>${title}</h3>${body}</article>`;
  const grid = cards => '<div class="metric-grid">' + cards.join('') + '</div>';
  const policyMCR = sub(hat(v("π")), row(words("MCR"), op(","), i));
  const policyICR = sub(hat(v("π")), row(words("ICR"), op(","), i));
  const pi = sub(v("π"), i);
  const chosenQ = sub(hat(v("q")), row(i, op(","), pi));
  const chosenC = sub(hat(v("c")), row(i, op(","), pi));
  const oracleQualityICR = sub(v("q"), row(i, op(","), words("oracle")));
  const MCR = {
    title: "MCR · Metric formulas",
    objective: equation("Marginal-Cost Routing: maximize predicted quality minus lambda times predicted cost", row(policyMCR, par(lambda), op("∈"), argmax(j), par(row(qhat, op("−"), lambda, chat)))),
    html: grid([
      card('PIR · Preference-Integrated Regret',
        equation("Normalized regret at alpha", row(Rnorm, par(alpha), op("="), avg(bracket(row(max(j), Unorm, par(alpha), op("−"), selectedUnorm, par(alpha)))))) +
        equation("PIR integrates normalized regret uniformly over alpha", row(metric("PIR"), op("="), sub(v("E"), row(alpha, op("∼"), v("U"), par(row(n(0), op(","), n(1))))), bracket(row(Rnorm, par(alpha))), op("="), tag("msubsup", op("∫") + n(0) + n(1)), Rnorm, par(alpha), words(" d"), alpha)) +
        equation("Normalized regret relation for alpha less than one", row(Rnorm, par(alpha), op("="), frac(row(regretMCR, par(lambda)), row(n(1), op("+"), lambda, sC)), op(","), words("  "), n(0), op("≤"), alpha, op("&lt;"), n(1))) +
        equation("Bounds on normalized regret and PIR", row(n(0), op("≤"), Rnorm, par(alpha), op("≤"), n(1), op(","), words("  "), n(0), op("≤"), metric("PIR"), op("≤"), n(1))), true)
    ])
  };
  const ICR = {
    title: "ICR · Metric formulas",
    objective: equation("Individual-Cost Routing: maximize predicted quality among predicted feasible models", row(policyICR, par(b), op("∈"), argmax(row(j, op(":"), chat, op("≤"), b)), qhat)),
    html: grid([
      card('IBVR · Individual Budget Violation Rate',
        equation("Budget violation rate", row(metric("IBVR"), par(b), op("="), avg(par(row(n(1), op("−"), Fi)))))),
      card('IBVM · Individual Budget Violation Magnitude',
        equation("Average positive excess cost", row(metric("IBVM"), par(b), op("="), avg(positive(row(ct, op("−"), b)))))),
      card('FQR · Feasible Quality Regret',
        equation("Feasible quality regret, defined only for a nonempty feasible set", row(metric("FQR"), par(b), op("="), frac(row(sum("i", "N"), Fi, bracket(row(oracleQualityICR, par(b), op("−"), qt))), row(sum("i", "N"), Fi)))) +
        equation("Condition for FQR to be defined", row(sum("i", "N"), Fi, op("&gt;"), n(0)))),
      card('FSE · Feasibility Set Error',
        equation("Feasibility set error across eligible query-model pairs", row(metric("FSE"), par(b), op("="), frac(n(1), row(N, K)), sum("i", "N"), sum("j", "K"), indicator(row(par(row(chat, op("≤"), b)), op("≠"), par(row(cij, op("≤"), b)))))))
    ])
  };
  const ACR = {
    title: "ACR · Metric formulas",
    objective: equation("Aggregate-Cost Routing objective", row(max(v("π")), avg(chosenQ))) +
      equation("Aggregate mean cost constraint", row(avg(chosenC), op("≤"), beta)),
    html: grid([
      card('AOG · Aggregate Oracle Gap',
        equation("Oracle gap for truly budget-feasible policies", row(metric("AOG"), par(beta), op("="), Qoracle, par(beta), op("−"), Qbar, par(beta))) +
        equation("True budget feasibility required for AOG", row(Cbar, par(beta), op("≤"), beta))),
      card('ABV · Aggregate Budget Violation',
        equation("Aggregate mean cost excess", row(metric("ABV"), par(beta), op("="), positive(row(Cbar, par(beta), op("−"), beta))))),
      card('ABU · Aggregate Budget Utilization',
        equation("Aggregate budget utilization at positive budgets", row(metric("ABU"), par(beta), op("="), frac(row(Cbar, par(beta)), beta), op(","), words("  "), beta, op("&gt;"), n(0))), true)
    ])
  };
  window.ORBIT_METRICS = {MCR, ICR, ACR};
})();
