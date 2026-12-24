import unittest
from dataclasses import dataclass
from typing import Optional, Union

from .serializable_data_class import SerializableDataClass


@dataclass
class PromptData(SerializableDataClass):
    prompt: str | None = None
    options: dict | None = None


@dataclass
class PromptSchema(SerializableDataClass):
    id: str
    project_id: str
    _xact_id: str
    name: str
    slug: str
    description: str | None
    prompt_data: PromptData
    tags: list[str] | None


@dataclass
class ToolEndpoint(SerializableDataClass):
    url: str
    timeout: int = 30


@dataclass
class ModelEndpoint(SerializableDataClass):
    model: str
    temperature: float = 0.0


@dataclass
class CompositeSchema(SerializableDataClass):
    optional_prompt: PromptData | None = None
    legacy_optional_prompt: Optional[PromptData] = None
    prompt_list: list[PromptData] | None = None
    legacy_prompt_list: Optional[list[PromptData]] = None
    target: PromptData | str = ""
    legacy_target: Union[PromptData, str] = ""
    endpoint: ToolEndpoint | ModelEndpoint | None = None
    items: list[ToolEndpoint | str] | None = None


class TestSerializableDataClass(unittest.TestCase):
    def test_from_dict_deep_with_none_values(self):
        """Test that from_dict_deep correctly handles None values in nested objects."""
        test_dict = {
            "id": "456",
            "project_id": "123",
            "_xact_id": "789",
            "name": "test-prompt",
            "slug": "test-prompt",
            "description": None,
            "prompt_data": {"prompt": None, "options": None},
            "tags": None,
        }

        prompt = PromptSchema.from_dict_deep(test_dict)

        # Verify all fields were set correctly.
        self.assertEqual(prompt.id, "456")
        self.assertEqual(prompt.project_id, "123")
        self.assertEqual(prompt._xact_id, "789")
        self.assertEqual(prompt.name, "test-prompt")
        self.assertEqual(prompt.slug, "test-prompt")
        self.assertIsNone(prompt.description)
        self.assertIsNone(prompt.tags)

        # Verify nested object was created and its fields are None.
        self.assertIsInstance(prompt.prompt_data, PromptData)
        self.assertIsNone(prompt.prompt_data.prompt)
        self.assertIsNone(prompt.prompt_data.options)

        # Verify round-trip serialization works.
        round_trip = PromptSchema.from_dict_deep(prompt.as_dict())
        self.assertEqual(round_trip.as_dict(), test_dict)

    def test_from_dict_deep_pep604_optional_and_list_unions(self):
        payload = {
            "optional_prompt": {"prompt": "hello", "options": {"k": 1}},
            "legacy_optional_prompt": {"prompt": "legacy", "options": None},
            "prompt_list": [{"prompt": "p1"}, {"prompt": "p2"}],
            "legacy_prompt_list": [{"prompt": "lp1"}],
        }
        parsed = CompositeSchema.from_dict_deep(payload)
        self.assertIsInstance(parsed.optional_prompt, PromptData)
        self.assertEqual(parsed.optional_prompt.prompt, "hello")
        self.assertIsInstance(parsed.legacy_optional_prompt, PromptData)
        self.assertEqual(parsed.legacy_optional_prompt.prompt, "legacy")
        assert parsed.prompt_list is not None
        self.assertEqual(len(parsed.prompt_list), 2)
        self.assertIsInstance(parsed.prompt_list[0], PromptData)
        self.assertEqual(parsed.prompt_list[1].prompt, "p2")
        assert parsed.legacy_prompt_list is not None
        self.assertIsInstance(parsed.legacy_prompt_list[0], PromptData)

        none_parsed = CompositeSchema.from_dict_deep(
            {
                "optional_prompt": None,
                "legacy_optional_prompt": None,
                "prompt_list": None,
                "legacy_prompt_list": None,
            }
        )
        self.assertIsNone(none_parsed.optional_prompt)
        self.assertIsNone(none_parsed.legacy_optional_prompt)
        self.assertIsNone(none_parsed.prompt_list)
        self.assertIsNone(none_parsed.legacy_prompt_list)

    def test_from_dict_deep_mixed_primitive_and_dataclass_unions(self):
        from_strings = CompositeSchema.from_dict_deep(
            {
                "target": "raw-inline-target",
                "legacy_target": "legacy-inline-target",
                "endpoint": {"model": "gpt-4o-mini", "temperature": 0.2},
                "items": [{"url": "https://api.example.com"}, "fallback-tag"],
            }
        )
        self.assertEqual(from_strings.target, "raw-inline-target")
        self.assertEqual(from_strings.legacy_target, "legacy-inline-target")
        self.assertIsInstance(from_strings.endpoint, ModelEndpoint)
        self.assertEqual(from_strings.endpoint.model, "gpt-4o-mini")
        assert from_strings.items is not None
        self.assertIsInstance(from_strings.items[0], ToolEndpoint)
        self.assertEqual(from_strings.items[1], "fallback-tag")

        from_dicts = CompositeSchema.from_dict_deep(
            {
                "target": {"prompt": "structured"},
                "legacy_target": {"prompt": "legacy-structured"},
            }
        )
        self.assertIsInstance(from_dicts.target, PromptData)
        self.assertEqual(from_dicts.target.prompt, "structured")
        self.assertIsInstance(from_dicts.legacy_target, PromptData)
        self.assertEqual(from_dicts.legacy_target.prompt, "legacy-structured")


if __name__ == "__main__":
    unittest.main()
