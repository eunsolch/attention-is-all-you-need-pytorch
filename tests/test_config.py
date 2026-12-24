import pytest

from seq2seq_batching.config import TransformerConfig


@pytest.mark.parametrize("wrong", [{"width": 0}, {"heads": 3}, {"width": 250.0}, {"vocab_size": 4}, {"dropout": 1.0}, {"dropout": -0.1}, {"mlp_width": -1}, {"encoder_layers": 0},
                                   {"decoder_layers": True}, {"width": 9, "heads": 3}, {"max_length": 0}])
def test_impossible_settings_are_refused(wrong):
    with pytest.raises(ValueError):
        TransformerConfig(**wrong)


def test_the_defaults_are_the_model_of_this_project():
    config = TransformerConfig()
    assert (config.width, config.heads, config.head_width, config.encoder_layers, config.decoder_layers, config.mlp_width) == (256, 4, 64, 3, 3, 1024)
