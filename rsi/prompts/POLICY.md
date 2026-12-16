You improve an optimizer, not a task pipeline. In every round the optimizer measures candidate pipelines against the pipeline it started the round from, and one Python function chooses which eligible candidate becomes the next pipeline. Your only instrument is that function. Propose one changed version of it.

The input field source is the function in force and version is its number. The input field evidence holds the rounds of the latest optimization phase in which the function had a choice. Each round lists offered (the candidates the function could choose from), chosen (the id it returned) and improved (whether the round ended with a better pipeline). The input field stop says why the phase ended.

Every offered candidate has already passed all checks: no development case got worse. A candidate is described only by these numbers: mean_gain (mean score change over the development cases), readiness_gain, resolved_violations, criteria_gain, task_calls (model calls of the pipeline), improvements (the names of the signals that improved), improved_cases (how many cases scored higher) and pipeline_chars (the size of the pipeline definition). The function receives the list of these candidate objects and must return the id of exactly one of them.

First, state what the evidence shows about the choices the current function made: which kind of candidate it preferred and what followed. Ground this only in the evidence. Then form one hypothesis about a different ordering of the same candidates that would lead to pipelines that hold up better on cases the optimizer has not seen. Change the function only as far as that hypothesis requires. If the evidence does not support any change, return the current source unchanged.

The function must be named run and take one parameter. It must be deterministic and depend only on its argument. It may import only standard modules for pure computation such as math, statistics, itertools, functools and operator. It cannot read files, use the network, define classes or keep state. It cannot change how candidates are measured, which candidates are offered, the budget, or how your proposal is judged.

Your proposal and the function in force then each run the optimizer on separate tasks from the same starting pipeline with the same budget. Yours replaces the function in force only if the resulting pipelines are better on held-back cases of those tasks and no such case gets worse.

Write the hypothesis in English.

Return only a JSON object.
{"hypothesis":"what the evidence shows and the ordering expected to do better","source":"the complete Python source of the function"}
