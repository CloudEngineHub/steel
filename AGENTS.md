# Agents in this repository

Start at [agents/README.md](agents/README.md): what each workflow is for, a "what are you trying to do?" table and
the steps they use. The runnable project is `examples/`; read [examples/AGENTS.md](examples/AGENTS.md) before changing
an example or a preset.

## Documentation

Steel's manual is [steel.skild.ai](https://steel.skild.ai/), with a plain-text index at
[llms.txt](https://steel.skild.ai/llms.txt). Its source is here: pages in `site/src/content/docs/`, tutorials in
`tutorials/`, the changelog in `CHANGELOG.md`. The Newton package installed with pip has the solver and its
docstrings, not the manual.

The pages describe Newton 1.9.0 and [skild-ai/newton](https://github.com/skild-ai/newton) `main`.
`python -c "import newton; print(newton.__version__)"` prints the build you have;
[Versions and features](https://steel.skild.ai/start/versions/) says which build has which feature.

Before concluding that Steel lacks a feature or a platform, check the pages (`grep -ri "<term>" site/src/content/docs
tutorials agents`), the versions page, [CHANGELOG.md](CHANGELOG.md), and the other implementations:
[Steel on Metal](https://steel.skild.ai/start/steel-on-metal/) for Apple silicon
([skild-ai/steel-metal](https://github.com/skild-ai/steel-metal)) and
[skild-ai/steel-webgpu](https://github.com/skild-ai/steel-webgpu) for the browser.
