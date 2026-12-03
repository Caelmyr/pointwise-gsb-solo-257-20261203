"""Constrain the recorded data and analysis parameters before numerical work."""

from dataclasses import dataclass
from math import isfinite
import re

import numpy as np


class InputError(ValueError):
    """An acquisition or measurement request could not be used as entered."""


class MissingRecord(LookupError):
    """The specified local record does not exist."""


class Conflict(RuntimeError):
    """Local bytes disagreed with the stored identity or result."""


KEY = re.compile(r'[A-Za-z][A-Za-z0-9_.-]{0,63}\Z')
HASH = re.compile(r'[a-f0-9]{64}\Z')


def mapping(value, name):
    if not isinstance(value, dict):
        raise InputError(f'{name} must be an object.')
    return value


def series(value, name, minimum, maximum):
    if not isinstance(value, (list, tuple)) or not minimum <= len(value) <= maximum:
        raise InputError(f'{name} must contain {minimum} to {maximum} entries.')
    return value


def string(value, name, maximum=120):
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise InputError(f'{name} must be a nonempty string of at most {maximum} characters.')
    value = value.strip()
    if any(ord(letter)<32 for letter in value):
        raise InputError(f'{name} cannot contain control characters.')
    return value


def key(value, name='Identifier'):
    value = string(value,name,64)
    if not KEY.fullmatch(value):
        raise InputError(f'{name} must start with a letter and use letters, digits, dots, underscores or hyphens.')
    return value


def hash_value(value, name='Digest'):
    if not isinstance(value,str) or not HASH.fullmatch(value):
        raise InputError(f'{name} must be a lowercase SHA-256 digest.')
    return value


def number(value, name, lower, upper):
    if type(value) not in (int,float) or not isfinite(value) or not lower <= value <= upper:
        raise InputError(f'{name} must be finite and between {lower:g} and {upper:g}.')
    return float(value)


def integer(value, name, lower, upper):
    if type(value) is not int or not lower <= value <= upper:
        raise InputError(f'{name} must be an integer between {lower} and {upper}.')
    return value


def truth(value, name):
    if type(value) is not bool:
        raise InputError(f'{name} must be true or false.')
    return value


def option(value, name, permitted):
    if value not in permitted:
        raise InputError(f'{name} must be one of {", ".join(map(str,permitted))}.')
    return value


def unique(items, name):
    if len(set(items))!=len(items):
        raise InputError(f'{name} contains duplicate values.')
    return items


def finite_or_none(value):
    return float(value) if np.isfinite(value) else None


def circular(values):
    return (values+np.pi)%(2*np.pi)-np.pi


def order_axis(axis,name,size,minimum_step,maximum_step):
    if axis.shape!=(size,) or axis.dtype.kind!='f' or not np.isfinite(axis).all():
        raise InputError(f'{name} must contain {size} finite recorded numbers.')
    delta = np.diff(axis)
    if not np.logical_and(delta>=minimum_step,delta<=maximum_step).all():
        raise InputError(f'{name} must strictly increase at a physically allowed step.')
    return axis.astype(np.float64,copy=False)


@dataclass(frozen=True)
class Crop:
    first_row: int
    last_row: int
    first_col: int
    last_col: int

    @classmethod
    def parse(cls,options,shape,*,minimum_rows=1,minimum_cols=1):
        rows,cols = shape
        box = options.get('window')
        if box is None:
            result = cls(0,rows,0,cols)
        else:
            top,bottom,left,right = series(box,'Window [first row, last exclusive row, first channel, last exclusive channel]',4,4)
            result = cls(integer(top,'First row',0,rows-1),integer(bottom,'Last row',1,rows),
                         integer(left,'First channel',0,cols-1),integer(right,'Last channel',1,cols))
        if result.rows<minimum_rows or result.columns<minimum_cols:
            raise InputError(f'Window needs at least {minimum_rows} encoding rows and {minimum_cols} channels.')
        return result

    @property
    def rows(self):
        return self.last_row-self.first_row

    @property
    def columns(self):
        return self.last_col-self.first_col

    @property
    def slices(self):
        return slice(self.first_row,self.last_row),slice(self.first_col,self.last_col)

    def apply(self,data):
        return data[self.slices]

    def as_list(self):
        return [self.first_row,self.last_row,self.first_col,self.last_col]


def sample_at(options,shape):
    rows,cols = shape
    row,col = series(options.get('sample',[rows//2,cols//2]),'Native sample [row, channel]',2,2)
    return integer(row,'Sample encoding row',0,rows-1),integer(col,'Sample channel',0,cols-1)


def range_pair(value,name,minimum,maximum):
    left,right = series(value,name,2,2)
    inside = (number(left,name+' start',minimum,maximum),number(right,name+' end',minimum,maximum))
    if inside[0]>=inside[1]:
        raise InputError(f'{name} must increase.')
    return inside


def percentiles(values, percent=(5,50,95)):
    values = np.asarray(values)
    keep = values[np.isfinite(values)]
    return np.percentile(keep,percent).tolist() if keep.size else [None]*len(percent)


def counts(flags):
    unique_flags, observation_counts = np.unique(flags,return_counts=True)
    return {str(int(flag)):int(count) for flag,count in zip(unique_flags,observation_counts)}
