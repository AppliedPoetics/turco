from form_model.tag_prompts import (
    CHOICE_PROMPT_VARIANTS,
    PROMPT_VARIANTS,
    choice_variant,
    noul_variant,
)


def test_noul_variants_preserve_target_when_options_shuffle():
    seen = set()
    for variant in range(len(PROMPT_VARIANTS)):
        triple = noul_variant("poem", "sonnet", True, variant=variant, source={})
        assert triple.target == {"true": 1.0}
        assert triple.source["prompt_variant"] == variant
        assert triple.question.text
        seen.add(triple.question.text)
        target_ids = {option.identifier for option in triple.question.options}
        assert target_ids == {"true", "false"}
    assert len(seen) == len(PROMPT_VARIANTS)


def test_noul_negative_variant_preserves_false_target():
    triple = noul_variant("poem", "villanelle", False, variant=2, source={})
    assert triple.target == {"false": 1.0}


def test_choice_variants_cover_both_and_neither_targets():
    both = choice_variant("poem", "sonnet", "villanelle", "both", variant=0, source={})
    neither = choice_variant("poem", "sonnet", "villanelle", "neither", variant=1, source={})
    right = choice_variant("poem", "sonnet", "villanelle", "villanelle", variant=2, source={})
    assert both.target == {"both": 1.0}
    assert neither.target == {"neither": 1.0}
    assert right.target == {"tag_villanelle": 1.0}
    assert both.question.text != neither.question.text != right.question.text
    assert len(CHOICE_PROMPT_VARIANTS) == 3


def test_choice_variant_is_deterministic():
    first = choice_variant("poem", "sonnet", "villanelle", "sonnet", variant=1, source={})
    second = choice_variant("poem", "sonnet", "villanelle", "sonnet", variant=1, source={})
    assert first.to_dict() == second.to_dict()
