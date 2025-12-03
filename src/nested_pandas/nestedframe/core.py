# typing.Self and "|" union syntax don't exist in Python 3.9
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pyarrow as pa
from pandas._libs import lib
from pandas._typing import Any, AnyAll, Axis, IndexLabel
from pandas.api.extensions import no_default
from pandas.core.computation.eval import Expr, ensure_scope

from nested_pandas.nestedframe.expr import (
    _identify_aliases,
    _NestResolver,
    _SeriesFromNest,
    _subexprs_by_nest,
)
from nested_pandas.series.dtype import NestedDtype
from nested_pandas.series.packer import pack, pack_lists, pack_sorted_df_into_struct

pd.set_option("display.max_rows", 30)
pd.set_option("display.min_rows", 5)


class NestedFrame(pd.DataFrame):
    """A Pandas Dataframe extension with support for nested structure.

    See https://pandas.pydata.org/docs/development/extending.html#subclassing-pandas-data-structures
    """
    __pandas_priority__ = 4500
    _metadata = ['_aliases']

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._aliases = {}

    @property
    def _constructor(self) -> Self:
        return NestedFrame

    @property
    def _constructor_expanddim(self) -> Self:
        return NestedFrame

    @property
    def all_columns(self) -> dict:
        """returns a dictionary of columns for each base/nested dataframe"""
        columns = {'base': [col for col in self.columns if not isinstance(self[col].dtype, NestedDtype)]}
        nested_cols = [col for col in self.columns if isinstance(self[col].dtype, NestedDtype)]
        for col in nested_cols:
            columns[col] = self[col].dtype.fields
        return columns

    @property
    def nested_columns(self) -> list:
        """retrieves the base column names for all nested dataframes"""
        return [col for col in self.columns if isinstance(self[col].dtype, NestedDtype)]

    def _repr_html_(self) -> (str | None):
        """Override html representation"""
        if pd.get_option("display.notebook_repr_html"):
            base_repr = super()._repr_html_()
            if base_repr is None:
                return None
            return f"<div><b>NestedFrame</b><br/>{base_repr}</div>"
        return None

    def _parse_hierarchical_components(self, delimited_path: str, delimiter: str = '.') -> list[str]:
        """
        Given a string that may be a delimited path, parse it into its components,
        respecting backticks that are used to protect component names that may contain the delimiter.
        """
        if not isinstance(delimited_path, str):
            return [delimited_path]
        
        components = []
        current = []
        in_backtick = False
        
        for char in delimited_path:
            if char == '`':
                in_backtick = not in_backtick
            elif char == delimiter and not in_backtick:
                components.append(''.join(current))
                current = []
            else:
                current.append(char)
        
        if current:
            components.append(''.join(current))
        
        return components

    def _is_known_hierarchical_column(self, components: (list[str] | str)) -> bool:
        """Determine whether a string is a known hierarchical column name"""
        if isinstance(components, str):
            components = self._parse_hierarchical_components(components)
        
        if len(components) == 1:
            return components[0] in self.columns
        
        if len(components) == 2:
            nest_name, field = components
            if nest_name in self.nested_columns:
                return field in self[nest_name].dtype.fields
            return False
        
        return False

    def _is_known_column(self, components: (list[str] | str)) -> bool:
        """Determine whether a list of field components describes a known column name"""
        return components[0] in self.columns

    def __getitem__(self, item):
        """Adds custom __getitem__ behavior for nested columns"""
        if isinstance(item, str) and '.' in item:
            components = self._parse_hierarchical_components(item)
            if len(components) == 2 and self._is_known_hierarchical_column(components):
                nest_name, field = components
                return self[nest_name].nested.get_field(field)
        return super().__getitem__(item)

    def __setitem__(self, key, value):
        """Adds custom __setitem__ behavior for nested columns"""
        if isinstance(key, str) and '.' in key:
            components = self._parse_hierarchical_components(key)
            if len(components) == 2 and self._is_known_hierarchical_column(components):
                nest_name, field = components
                self[nest_name].nested.set_field(field, value)
                return
        super().__setitem__(key, value)

    def add_nested(self, obj, name: str, *, how: str = 'left', on: (None | str | list[str]) = None, 
                  dtype: (NestedDtype | pd.ArrowDtype | pa.DataType | None) = None) -> Self:
        """Packs input object to a nested column and adds it to the NestedFrame"""
        if isinstance(obj, pd.DataFrame):
            if dtype is None:
                packed = pack(obj)
            else:
                packed = pack(obj, dtype=dtype)
        else:
            if dtype is None:
                packed = pack_lists(obj)
            else:
                packed = pack_lists(obj, dtype=dtype)
        
        result = self.copy()
        result[name] = packed
        return result

    @classmethod
    def from_flat(cls, df, base_columns, nested_columns=None, on: (str | None) = None, name='nested'):
        """Creates a NestedFrame with base and nested columns from a flat dataframe."""
        if nested_columns is None:
            nested_columns = [col for col in df.columns if col not in base_columns]
        
        if on is not None:
            index_col = df[on]
            df = df.drop(columns=[on])
        else:
            index_col = df.index
        
        base_df = df[base_columns].drop_duplicates()
        nested_df = df[nested_columns]
        
        packed = pack_sorted_df_into_struct(nested_df, index_col)
        
        result = cls(base_df)
        result[name] = packed
        return result

    @classmethod
    def from_lists(cls, df, base_columns=None, list_columns=None, name='nested'):
        """Creates a NestedFrame with base and nested columns from a flat dataframe."""
        if base_columns is None:
            base_columns = []
        
        if list_columns is None:
            list_columns = [col for col in df.columns if col not in base_columns]
        
        base_df = df[base_columns].copy()
        list_data = df[list_columns]
        
        packed = pack_lists(list_data)
        
        result = cls(base_df)
        result[name] = packed
        return result

    def eval(self, expr: str, *, inplace: bool = False, **kwargs) -> (Any | None):
        """Evaluate a string describing operations on NestedFrame columns."""
        resolvers = kwargs.pop('resolvers', ())
        resolvers += (_NestResolver(self),)
        kwargs['resolvers'] = resolvers
        
        if inplace:
            result = self.copy()
            result.eval(expr, inplace=True, **kwargs)
            self.update(result)
            return None
        else:
            return super().eval(expr, inplace=False, **kwargs)

    def extract_nest_names(self, expr: str, local_dict=None, global_dict=None, 
                         resolvers=(), level: int = 0, target=None, **kwargs) -> set[str]:
        """Parse expression and identify nesting types."""
        resolvers += (_NestResolver(self),)
        engine = ensure_scope(level + 1, global_dict=global_dict, local_dict=local_dict,
                            resolvers=resolvers, target=target, **kwargs)
        
        parsed_expr = Expr(expr, engine=engine, parser='pandas')
        aliases = _identify_aliases(parsed_expr.terms)
        subexprs = _subexprs_by_nest(parsed_expr.terms, aliases)
        
        nest_names = set()
        for nest_name, _ in subexprs.items():
            if nest_name != 'base':
                nest_names.add(nest_name)
        
        return nest_names

    def query(self, expr: str, *, inplace: bool = False, **kwargs) -> (NestedFrame | None):
        """Query the columns of a NestedFrame with a boolean expression."""
        resolvers = kwargs.pop('resolvers', ())
        resolvers += (_NestResolver(self),)
        kwargs['resolvers'] = resolvers
        
        if inplace:
            result = self.copy()
            result.query(expr, inplace=True, **kwargs)
            self.update(result)
            return None
        else:
            return super().query(expr, inplace=False, **kwargs)

    def _set_filtered_flat_df(self, nest_name, flat_df):
        """Set a filtered flat dataframe for a nested column"""
        nested_series = self[nest_name]
        nested_series.array.set_flat_df(flat_df)
        self[nest_name] = nested_series

    def _resolve_dropna_target(self, on_nested, subset):
        """resolves the target layer for a given set of dropna kwargs"""
        if on_nested is False:
            return 'base'
        elif isinstance(on_nested, str):
            return on_nested
        else:
            if subset is None:
                return 'base'
            first_col = subset[0] if isinstance(subset, (list, tuple)) else subset
            if '.' in first_col:
                return first_col.split('.')[0]
            return 'base'

    def dropna(self, *, axis: Axis = 0, how: (AnyAll | lib.NoDefault) = no_default,
              thresh: (int | lib.NoDefault) = no_default, on_nested: bool = False,
              subset: (IndexLabel | None) = None, inplace: bool = False,
              ignore_index: bool = False) -> (NestedFrame | None):
        """Remove missing values for one layer of the NestedFrame."""
        target = self._resolve_dropna_target(on_nested, subset)
        
        if target == 'base':
            return super().dropna(axis=axis, how=how, thresh=thresh,
                                subset=subset, inplace=inplace,
                                ignore_index=ignore_index)
        else:
            if inplace:
                result = self.copy()
                result.dropna(axis=axis, how=how, thresh=thresh,
                            on_nested=on_nested, subset=subset,
                            inplace=False, ignore_index=ignore_index)
                self.update(result)
                return None
            else:
                result = self.copy()
                nested_series = result[target]
                flat_df = nested_series.array.flat_df.dropna(axis=axis, how=how, thresh=thresh,
                                                           subset=subset)
                result._set_filtered_flat_df(target, flat_df)
                return result

    def sort_values(self, by, *, axis=0, ascending=True, inplace=False,
                   kind='quicksort', na_position='last', ignore_index=False, key=None):
        """Sort by the values along either axis."""
        if isinstance(by, str) and '.' in by:
            nest_name, field = by.split('.')
            if nest_name in self.nested_columns:
                flat_df = self[nest_name].array.flat_df.sort_values(
                    by=field, ascending=ascending, kind=kind, na_position=na_position)
                
                if inplace:
                    self._set_filtered_flat_df(nest_name, flat_df)
                    return None
                else:
                    result = self.copy()
                    result._set_filtered_flat_df(nest_name, flat_df)
                    return result
        
        return super().sort_values(by=by, axis=axis, ascending=ascending,
                                 inplace=inplace, kind=kind,
                                 na_position=na_position,
                                 ignore_index=ignore_index, key=key)

    def reduce(self, func, *args, **kwargs) -> NestedFrame:
        """Apply a function to each top-level row of the NestedFrame."""
        if not args:
            raise ValueError("Must specify at least one column to reduce")
        
        columns = args
        nested_cols = [col for col in columns if col in self.nested_columns]
        base_cols = [col for col in columns if col not in nested_cols]
        
        results = []
        for _, row in self.iterrows():
            args = []
            for col in base_cols:
                args.append(row[col])
            for col in nested_cols:
                args.append(row[col].to_numpy())
            
            result = func(*args, **kwargs)
            if isinstance(result, dict):
                results.append(result)
            else:
                results.append({'result': result})
        
        return NestedFrame(results)

    def to_parquet(self, path, by_layer=False, **kwargs) -> None:
        """Creates parquet file(s) with the data of a NestedFrame."""
        if by_layer:
            os.makedirs(path, exist_ok=True)
            
            # Save base layer
            base_cols = self.all_columns['base']
            base_df = self[base_cols]
            base_df.to_parquet(os.path.join(path, 'base.parquet'), **kwargs)
            
            # Save nested layers
            for nest_name in self.nested_columns:
                nest_df = self[nest_name].array.flat_df
                nest_df.to_parquet(os.path.join(path, f'{nest_name}.parquet'), **kwargs)
        else:
            super().to_parquet(path, engine='pyarrow', **kwargs)
