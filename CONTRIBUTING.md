# Contributing to pythia

Bug reports, documentation fixes and new models are welcome.

- **Report a bug:** open an [issue](https://github.com/thedatumorg/pythia/issues) with a short example
  that reproduces it, the model name, and your Python and pythia versions.
- **Change the code:** open a pull request against `main`. For larger changes, open an issue first.

```bash
git clone https://github.com/thedatumorg/pythia.git
cd pythia
pip install -e ".[all,dev]"
pytest                 # add --run-fm for foundation models, --run-slow for slow models
```

If your change copies or adapts code from another project, name the project and its license in the pull
request. Code without a license, or under a license that forbids commercial use, cannot be included.

The [contributing guide](https://thedatumorg.github.io/pythia/more.html) explains how to add a model and
build the documentation. By contributing, you agree that your work is released under the Apache License 2.0.
