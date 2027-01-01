# Contributing to DECS

Thank you for your interest in DECS. You can help in many ways, and most of them need no knowledge of the solver.

| You want to | Do this |
|---|---|
| ask a question | open an [issue](https://github.com/duc-nguyen1410/decs/issues) and start its title with "Question:" |
| report a bug | open an issue, see [below](#report-a-bug) |
| improve the docs | open a pull request, also for a single sentence |
| add your own flow | see [Add a model](#add-a-model) |
| change the solver | open an issue first, so that we can agree on the idea before you spend time on it |

## Report a bug

Please give us what we need to see the problem ourselves:

1. A **short script** that shows it, on a small grid if possible.
2. What you **expected**, and what you **got**. Copy the full error message or the last lines of the log.
3. The DECS release or commit (`git log -1 --format=%h`), the Dedalus version, and the number of processes.

If Newton does not converge, that is often not a bug. The guide [Which options to use](docs/guide.md) may help first. You are still welcome to ask.

## Add a model

A new flow is one Python class.

1. Read [Adding a new problem](docs/new_problem.md).
2. Follow the complete example, [plane Couette flow](docs/plane_couette.md). It ends with a [checklist](docs/plane_couette.md#checklist-for-your-own-model).
3. Put the class in `decs/physics/`, its import in `decs/physics/__init__.py`, and its tests in `tests/`.
4. Add a row to the table in [the models page](docs/models.md). Write *validated* only if the model reproduces a published result, and name the paper.

## Change the code

1. Fork the repository and start a branch from `development`:

   ```bash
   git checkout -b my-change origin/development
   ```

2. Make one change at a time. Small pull requests are easier to read.
3. Add a test. For a bug, the test should fail before your change and pass after it.
4. Run the tests of the part you changed, for example:

   ```bash
   python -m pytest tests/test_plane_couette.py
   ```

   Before you open the pull request, run all of them with `python -m pytest tests`.
5. Open the pull request against `development`, not `main`. Say what changes, why, and how you checked it.

[Code layout and tests](docs/development.md) explains what each file does.

## Style

Many readers of this code are students who see it for the first time.

- Write plain language and short sentences, in the code and in the docs.
- Say in a docstring what each function does, what goes in and what comes out.
- State the equations, units and boundary conditions of a model in its docstring.
- Prefer clear names. The usual symbols of the field (`Ra`, `Pr`, `dt`) are fine.
- Keep the names of existing options and files: scripts of other users depend on them.
- Give numbers only from a run or a cited paper.

## License and credit

DECS has the [MIT License](LICENSE). By contributing, you agree that your work is shared under the same license.

If you used DECS for a paper, please tell us in an issue. How to cite DECS is written in the [ReadMe](ReadMe.md#how-to-cite).
