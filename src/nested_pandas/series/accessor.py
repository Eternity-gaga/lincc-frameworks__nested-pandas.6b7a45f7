# Python 3.9 doesn't support "|" for types
from __future__ import annotations

from collections import defaultdict
from collections.abc import Generator, Mapping
from typing import cast

import numpy as np
import pandas as pd
import pyarrow as pa
from numpy.typing import ArrayLike
from pandas.api.extensions import register_series_accessor

from nested_pandas.series.dtype import NestedDtype
from nested_pandas.series.packer import pack_sorted_df_into_struct

__all__ = ["NestSeriesAccessor"]


@register_series_accessor("nest")
class NestSeriesAccessor(Mapping):
    """Accessor for operations on Series of NestedDtype

    This accessor implements `MutableMapping` interface over the fields of the
    struct, so you can access, change and delete the fields as if it was a
    dictionary, with `[]`, `[] =` and `del` operators.
    """

    def __init__(self, series):
        self._series = series
        self._check_series(series)

    @staticmethod
    def _check_series(series):
        if not isinstance(series.dtype, NestedDtype):
            raise AttributeError("Can only use .nest accessor with a NestedDtype")

    def to_lists(self, fields: (list[str] | None)=None) -> pd.DataFrame:
        if fields is None:
            fields = self.fields
        return pd.DataFrame({field: self.get_list_series(field) for field in fields})

    def to_flat(self, fields: (list[str] | None)=None) -> pd.DataFrame:
        if fields is None:
            fields = self.fields
        return pd.DataFrame({field: self.get_flat_series(field) for field in fields})

    @property
    def list_lengths(self) -> list[int]:
        return [len(lst) for lst in self._series]

    @property
    def flat_length(self) -> int:
        return sum(self.list_lengths)

    @property
    def fields(self) -> list[str]:
        return list(self._series.dtype.fields.keys())

    def with_field(self, field: str, value: ArrayLike) -> pd.Series:
        return self.with_flat_field(field, value)

    def with_flat_field(self, field: str, value: ArrayLike) -> pd.Series:
        if not isinstance(value, (np.ndarray, pd.Series)):
            value = np.asarray(value)
        if len(value) != self.flat_length:
            raise ValueError(f"Length of value ({len(value)}) must match flat_length ({self.flat_length})")
        
        new_fields = {**self._series.dtype.fields, field: value.dtype}
        new_dtype = NestedDtype(new_fields)
        return pd.Series(self._series.array, dtype=new_dtype)

    def with_list_field(self, field: str, value: ArrayLike) -> pd.Series:
        if len(value) != len(self._series):
            raise ValueError(f"Length of value ({len(value)}) must match series length ({len(self._series)})")
        
        new_fields = {**self._series.dtype.fields, field: value.dtype}
        new_dtype = NestedDtype(new_fields)
        return pd.Series(self._series.array, dtype=new_dtype)

    def with_filled_field(self, field: str, value: ArrayLike) -> pd.Series:
        if len(value) != len(self._series):
            raise ValueError(f"Length of value ({len(value)}) must match series length ({len(self._series)})")
        
        # Create repeated values for each list
        repeated_values = [np.full(length, val) for val, length in zip(value, self.list_lengths)]
        return self.with_list_field(field, repeated_values)

    def without_field(self, field: (str | list[str])) -> pd.Series:
        if isinstance(field, str):
            field = [field]
        
        remaining_fields = [f for f in self.fields if f not in field]
        if not remaining_fields:
            raise ValueError("Cannot remove all fields from nested series")
            
        new_fields = {f: self._series.dtype.fields[f] for f in remaining_fields}
        new_dtype = NestedDtype(new_fields)
        return pd.Series(self._series.array, dtype=new_dtype)

    def query_flat(self, query: str) -> pd.Series:
        flat_df = self.to_flat()
        mask = flat_df.eval(query)
        return self._series[mask]

    def get_flat_index(self) -> pd.Index:
        return pd.RangeIndex(self.flat_length)

    def get_flat_series(self, field: str) -> pd.Series:
        if field not in self.fields:
            raise KeyError(f"Field '{field}' not found")
        return pd.Series(np.concatenate(self._series.str[field]), index=self.get_flat_index())

    def get_list_series(self, field: str) -> pd.Series:
        if field not in self.fields:
            raise KeyError(f"Field '{field}' not found")
        return self._series.str[field]

    def __getitem__(self, key: (str | list[str])) -> pd.Series:
        if isinstance(key, str):
            return self.get_list_series(key)
        return self.to_lists(key)

    def __setitem__(self, key: str, value: ArrayLike) -> None:
        if len(value) == len(self._series):
            self._series = self.with_list_field(key, value)
        elif len(value) == self.flat_length:
            self._series = self.with_flat_field(key, value)
        else:
            raise ValueError("Length of value must match either series length or flat_length")

    def __iter__(self) -> Generator[str, None, None]:
        yield from self.fields

    def __len__(self) -> int:
        return len(self.fields)

    def __eq__(self, other) -> bool:
        if not isinstance(other, NestSeriesAccessor):
            return False
        return self._series.equals(other._series)

    def clear(self) -> None:
        raise NotImplementedError("Cannot clear all fields from nested series")
