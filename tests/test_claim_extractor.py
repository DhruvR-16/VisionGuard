"""Claim extraction against hand-written expected parses."""

import pytest

from visionguard.pipeline.claim_extractor import ClaimExtractor
from visionguard.schemas import ClaimType, Polarity


def texts(sentence):
    return [c.text for c in ClaimExtractor().extract_claims(sentence)]


EXPECTED = {
    # Subjects must survive participles: v1 produced "a red shirt is riding a bicycle is near a park".
    "A young boy wearing a red shirt is riding a bicycle near a park.": [
        "There is a boy.", "There is a shirt.", "There is a bicycle.", "There is a park.",
        "The boy is young.", "The shirt is red.",
        "The boy is wearing the shirt.", "The boy is riding the bicycle.", "The boy is next to the park.",
    ],
    "Two dogs are playing on the grass.": [
        "There is a dog.", "There is grass.", "There are two dogs.", "The dogs are playing.", "The dogs are on the grass.",
    ],
    "There is a dog and a cat on the sofa.": [
        "There is a dog.", "There is a cat.", "There is a sofa.", "The dog is on the sofa.", "The cat is on the sofa.",
    ],
    "The laptop is on top of the desk.": ["There is a laptop.", "There is a desk.", "The laptop is on the desk."],
    "The cup is to the left of the laptop.": ["There is a cup.", "There is a laptop.", "The cup is left of the laptop."],
    "The red car is larger than the blue truck.": [
        "There is a car.", "There is a truck.", "The car is red.", "The truck is blue.", "The car is larger than the truck.",
    ],
    "A truck parked on the street is yellow.": [
        "There is a truck.", "There is a street.", "The truck is parked.", "The truck is on the street.", "The truck is yellow.",
    ],
    "A woman is holding a cup and a man is riding a horse.": [
        "There is a woman.", "There is a cup.", "There is a man.", "There is a horse.",
        "The woman is holding the cup.", "The man is riding the horse.",
    ],
    "A dog sits next to a bench. It is brown.": [
        "There is a dog.", "There is a bench.", "The dog is sitting.", "The dog is next to the bench.", "The dog is brown.",
    ],
    # Words that look like verbs but are not.
    "A tall building is behind the painting.": [
        "There is a building.", "There is a painting.", "The building is tall.", "The building is behind the painting.",
    ],
    "The dog is an astronaut.": ["There is a dog.", "The dog is an astronaut."],
    "There are three fire hydrants in the image.": ["There is a fire hydrant.", "There are three fire hydrants."],
    # From COCO captions.
    "A man in a hat and glasses is sitting on a boat.": [
        "There is a man.", "There is a hat.", "There are glasses.", "There is a boat.", "The man is wearing the hat.",
        "The man is wearing the glasses.", "The man is sitting.", "The man is on the boat.",
    ],
    "A very cute small red bench by some tall stools.": [
        "There is a bench.", "There is a stool.", "The bench is small.", "The bench is red.", "The stools are tall.",
        "The bench is next to the stools.",
    ],
    "The orange is below the person.": ["There is an orange.", "There is a person.", "The orange is below the person."],
    "A plate that has a sandwich on it.": ["There is a plate.", "There is a sandwich.", "The plate has a sandwich."],
    # "camera" and "photo" used to push ordinary claims out of scope.
    "A camera is on the table.": ["There is a camera.", "There is a table.", "The camera is on the table."],
}


@pytest.mark.parametrize("sentence", EXPECTED)
def test_expected_claims(sentence):
    assert texts(sentence) == EXPECTED[sentence]


@pytest.mark.parametrize("sentence, claim, polarity", [
    ("There is no dog in the image.", "There is no dog.", Polarity.NEGATIVE),
    ("There are no cars on the road.", "There is no car on the road.", Polarity.NEGATIVE),
    ("The bus is not red.", "The bus is not red.", Polarity.NEGATIVE),
    ("A man without a hat is smiling.", "The man does not have a hat.", Polarity.NEGATIVE),
    ("The bus is red.", "The bus is red.", Polarity.POSITIVE),
])
def test_polarity(sentence, claim, polarity):
    found = {c.text: c.polarity for c in ClaimExtractor().extract_claims(sentence)}
    assert found[claim] == polarity


def test_negated_object_is_not_asserted_to_exist():
    assert texts("There is no dog in the image.") == ["There is no dog."]


@pytest.mark.parametrize("sentence, claim_type", [
    ("The bus is red.", ClaimType.COLOR),
    ("The bench is wooden.", ClaimType.ATTRIBUTE),
    ("There are four sheep.", ClaimType.OBJECT_COUNT),
    ("A man is running.", ClaimType.ACTION),
    ("A man is riding a horse.", ClaimType.INTERACTION),
    ("The cat is under the table.", ClaimType.SPATIAL_RELATION),
    ("The cat is smaller than the dog.", ClaimType.COMPARISON),
    ("The sign says STOP.", ClaimType.OCR_TEXT),
    ("The scene is outdoors.", ClaimType.SCENE),
    ("The man is a chef.", ClaimType.IDENTITY),
    ("This photograph was taken in 1920.", ClaimType.EXTERNAL_KNOWLEDGE),
    ("A dog is sitting in Paris.", ClaimType.EXTERNAL_KNOWLEDGE),
])
def test_claim_type(sentence, claim_type):
    assert ClaimExtractor().extract_claims(sentence)[-1].type == claim_type


def test_structure_and_dependencies():
    claims = ClaimExtractor().extract_claims("Two men are riding a brown horse.")
    by_text = {c.text: c for c in claims}
    man, horse = by_text["There is a man."], by_text["There is a horse."]
    riding = by_text["The men are riding the horse."]
    assert (riding.subject, riding.predicate, riding.target) == ("man", "riding", "horse")
    assert riding.dependencies == [man.claim_id, horse.claim_id]
    assert by_text["There are two men."].count == 2
    assert by_text["The horse is brown."].dependencies == [horse.claim_id]


@pytest.mark.parametrize("text", ["", "   ", "...", "Hello!"])
def test_text_without_claims(text):
    assert texts(text) == []


def test_the_camera_people_look_at_is_not_in_the_picture():
    assert [c.subject for c in ClaimExtractor().extract_claims("A man is smiling for the camera.")] == ["man", "man"]
    assert "camera" in [c.subject for c in ClaimExtractor().extract_claims("A man is holding a camera.")]
