from inspect_ai.model import modelapi


@modelapi(name="axis_hf")
def axis_hf():
    from .provider import AxisHF
    return AxisHF
