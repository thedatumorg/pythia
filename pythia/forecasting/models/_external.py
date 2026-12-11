"""Models whose network code is not distributed with pythia.

The authors' repositories of these models do not carry a licence, so their code cannot be
redistributed. pythia ships the forecaster (data handling, training, evaluation) and expects the
network class from the user::

    import pythia.forecasting as pf
    pf.register_external_model("simpletm", MySimpleTMModel)   # a torch.nn.Module class
    model = pf.create_forecaster("simpletm", pred_len=24, ...)
"""

_TORCH_FORWARD = "forward(x_enc, x_mark_enc, x_dec, x_mark_dec) -> (batch, pred_len, channels)"

# registry name -> paper, authors' repository, and the class interface the forecaster expects
EXTERNAL_MODELS = {
    "gpt4ts": dict(
        paper="Zhou et al. (2023), One Fits All: Power General Time Series Analysis by Pretrained LM, NeurIPS",
        url="https://github.com/DAMO-DI-ML/NeurIPS2023-One-Fits-All",
        interface="Model(configs, device); forward(x, itr) -> (batch, pred_len, channels)"),
    "patchmlp": dict(
        paper="Tang & Zhang (2025), Unlocking the Power of Patch: Patch-Based MLP for Long-Term Time Series "
              "Forecasting, AAAI",
        url="https://github.com/TangPeiwang/PatchMLP",
        interface="Model(configs); forward(x_enc, x_mark_enc, x_dec, x_mark_dec, mask) -> (batch, pred_len, channels)"),
    "simmtm": dict(
        paper="Dong et al. (2023), SimMTM: A Simple Pre-Training Framework for Masked Time-Series Modeling, NeurIPS",
        url="https://github.com/thuml/SimMTM",
        interface=f"Model(configs); {_TORCH_FORWARD}"),
    "simpletm": dict(
        paper="Chen et al. (2025), SimpleTM: A Simple Baseline for Multivariate Time Series Forecasting, ICLR",
        url="https://github.com/vsingh-group/SimpleTM",
        interface=f"Model(configs); {_TORCH_FORWARD}"),
}

_REGISTERED = {}


def register_external_model(name, model_cls):
    """Provide the network class of a model whose code is not distributed with pythia.

    Parameters
    ----------
    name : str
        ``"gpt4ts"``, ``"patchmlp"``, ``"simmtm"`` or ``"simpletm"``.
    model_cls : type or callable
        Builds the network; the expected interface is shown on the model's documentation page.
        You are responsible for having the right to use the code.
    """
    if name not in EXTERNAL_MODELS:
        raise ValueError(f"{name!r} is not an external model; choose from {sorted(EXTERNAL_MODELS)}")
    if not callable(model_cls):
        raise TypeError("model_cls must be a class or a callable that builds the network")
    _REGISTERED[name] = model_cls


def missing_model_code(name):
    """Why model ``name`` cannot be built yet, or None (its code is included or was registered)."""
    if name not in EXTERNAL_MODELS or name in _REGISTERED:
        return None
    info = EXTERNAL_MODELS[name]
    return (f"the network code of {name!r} is not included in pythia because the authors' repository "
            f"({info['url']}) has no licence. Get it from the authors, adapt it to "
            f"`{info['interface']}`, and call pythia.forecasting.register_external_model({name!r}, YourModel).")


def external_model(name):
    """Stand-in for the missing network class: builds the registered class, or explains what to do."""

    class ExternalModel:
        def __new__(cls, *args, **kwargs):
            reason = missing_model_code(name)
            if reason:
                raise ImportError(reason)
            return _REGISTERED[name](*args, **kwargs)

    return ExternalModel
