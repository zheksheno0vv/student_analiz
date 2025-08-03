from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import uvicorn

students_app = FastAPI()

model = joblib.load('model_student.pkl')
scaler = joblib.load('scaler (1).pkl')


class StudentsSchema(BaseModel):
    reading_score: int
    writing_score: int
    gender_male: int
    race_ethnicity_group: str
    parental_level_of_education_bachelor: str
    lunch_standard: int
    test_preparation_course_none: int


@students_app.post('/predict')
async def predict(student: StudentsSchema):
    print(student)
    student_dict = student.dict()
    print(student_dict)

    new_group = student_dict.pop('race_ethnicity_group')

    group_0_or_1 = [
        1 if new_group == 'B' else 0 ,
        1 if new_group == 'C' else 0,
        1 if new_group == 'D' else 0,
        1 if new_group == 'E' else 0,
    ]



    new_level = student_dict.pop('parental_level_of_education_bachelor')

    level_0_or_1 = [
        1 if new_level == "bachelor's degree" else 0,
        1 if new_level == "high school" else 0,
        1 if new_level == "master's degree" else 0,
        1 if new_level == "some college" else 0,
        1 if new_level == "some high school" else 0,
    ]

    features = [
                   student.reading_score,
                   student.writing_score,
                   student.gender_male
               ] + group_0_or_1 + level_0_or_1 + [
                   student.lunch_standard,
                   student.test_preparation_course_none
               ]

    scaled = scaler.transform([features])
    pred = model.predict(scaled)[0]


    return {"approved": pred}


if __name__ == '__main__':
    uvicorn.run(students_app, host='127.0.0.1', port=8001)
