from __future__ import annotations

from pydantic import BaseModel, Field


class Education(BaseModel):
    degree: str = Field(description="Name of the degree or certification")
    institution: str = Field(description="School or institution name, including city")
    start_date: str | None = Field(default=None, description="Start date, e.g. 'sep 2016'")
    end_date: str | None = Field(default=None, description="End date, e.g. 'feb 2017'")
    completed: bool = Field(default=False, description="Whether the degree was obtained (behaald)")


class Course(BaseModel):
    name: str = Field(description="Course or certification name")
    year: str | None = Field(default=None, description="Year completed, e.g. '2018'")
    completed: bool = Field(default=False, description="Whether the course was completed (behaald)")


class WorkExperience(BaseModel):
    title: str = Field(description="Job title")
    company: str = Field(description="Company name, including city")
    start_date: str | None = Field(default=None, description="Start date, e.g. 'sep 2017'")
    end_date: str | None = Field(
        default=None,
        description="End date, e.g. 'aug 2020'. Use 'heden' or 'present' if still active",
    )
    description: str | None = Field(default=None, description="Free-text job description")
    responsibilities: list[str] = Field(
        default_factory=list, description="List of responsibilities or tasks"
    )


class ResumeEntities(BaseModel):
    education: list[Education] = Field(default_factory=list)
    courses: list[Course] = Field(default_factory=list)
    work_experience: list[WorkExperience] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list, description="Technical or professional skills")
    traits: list[str] = Field(
        default_factory=list, description="Personal traits / eigenschappen"
    )
    hobbies: list[str] = Field(
        default_factory=list, description="Hobbies and interests"
    )
