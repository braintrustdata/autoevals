import dataclasses
import json
import types
from typing import Any, Union, get_args, get_origin


def _deserialize_value(field_type: Any, value: Any) -> Any:
    if isinstance(value, dict) and isinstance(field_type, type) and issubclass(field_type, SerializableDataClass):
        return field_type.from_dict_deep(value)
    origin = get_origin(field_type)
    if origin in (Union, types.UnionType):
        args = get_args(field_type)
        if value is None and type(None) in args:
            return None
        for t in args:
            if t is type(None):
                continue
            if isinstance(value, dict) and isinstance(t, type) and issubclass(t, SerializableDataClass):
                try:
                    return t.from_dict_deep(value)
                except TypeError:
                    pass
            elif isinstance(value, list) and get_origin(t) is list:
                try:
                    converted = _deserialize_value(t, value)
                except TypeError:
                    continue
                if converted is not value:
                    return converted
        return value
    if isinstance(value, list) and origin is list:
        args = get_args(field_type)
        if len(args) == 1:
            elem_type = args[0]
            if isinstance(elem_type, type) and issubclass(elem_type, SerializableDataClass):
                return [elem_type.from_dict_deep(i) if isinstance(i, dict) else i for i in value]
            if get_origin(elem_type) in (Union, types.UnionType):
                return [_deserialize_value(elem_type, i) for i in value]
    return value


class SerializableDataClass:
    def as_dict(self):
        """Serialize the object to a dictionary."""
        return dataclasses.asdict(self)

    def as_json(self, **kwargs):
        """Serialize the object to JSON."""
        return json.dumps(self.as_dict(), **kwargs)

    def __getitem__(self, item: str):
        return getattr(self, item)

    @classmethod
    def from_dict(cls, d: dict):
        """Deserialize the object from a dictionary. This method
        is shallow and will not call from_dict() on nested objects."""
        fields = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in d.items() if k in fields}
        return cls(**filtered)

    @classmethod
    def from_dict_deep(cls, d: dict):
        """Deserialize the object from a dictionary. This method
        is deep and will call from_dict_deep() on nested objects."""
        fields = {f.name: f for f in dataclasses.fields(cls)}
        filtered = {k: _deserialize_value(fields[k].type, v) for k, v in d.items() if k in fields}
        return cls(**filtered)
