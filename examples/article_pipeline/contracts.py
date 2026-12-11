"""Contracts shared by the article pipeline skills and the host script."""

from dataclasses import dataclass
from typing import List


@dataclass
class ArticleRequest:
    topic: str


@dataclass
class Article:
    title: str
    article: str


@dataclass
class IllustrationRequest:
    title: str
    article: str


@dataclass
class Illustration:
    svg: str


@dataclass
class TranslationRequest:
    title: str
    article: str


@dataclass
class ArabicArticle:
    title: str
    article: str


@dataclass
class QuizRequest:
    title: str
    article: str


@dataclass
class Question:
    question: str
    options: List[str]
    answer: str


@dataclass
class Quiz:
    questions: List[Question]
