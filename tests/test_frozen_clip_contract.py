import inspect

from mdetr_gv2.models.text.frozen_clip_text import FrozenCLIPTextEncoder


def test_clip_freezing_is_configurable_in_source():
    source = inspect.getsource(FrozenCLIPTextEncoder)
    assert "set_frozen" in source
    assert "requires_grad_(not self.frozen)" in source
    assert "if self.frozen:" in source
    assert "torch.no_grad()" in source
