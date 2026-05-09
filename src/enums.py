from enum import auto, StrEnum


class SearchType(StrEnum):
    LOOKING_FOR_WORK = auto()
    LOOKING_FOR_PERFORMER = auto()


class JobType(StrEnum):
    PROJECT = auto()
    PERMANENT = auto()
