from pydantic import BaseModel,Field
from typing import Annotated,Literal


class MachineInput(BaseModel):
    type: Annotated[Literal['L', 'M', 'H'],Field(...,description='Types of machine')]
    air_temperature_k:Annotated[ float,Field(...,gt=290, lt=400,description='Air temperature')]
    process_temperature_k: Annotated[float ,Field(...,gt=300, lt=400,description='process temperature')]
    rotational_speed_rpm: Annotated[float ,Field(...,gt=1160, lt=2900,description='rotational Speed')]
    torque_nm: Annotated[float ,Field(...,gt=2, lt=80,description='torque')]
    tool_wear_min: Annotated[ float ,Field(...,ge=0, lt=270,description='tool wear ')]

COLS = {  # API field -> training column name
    'type': 'Type',
    'air_temperature_k': 'Air temperature [K]',
    'process_temperature_k': 'Process temperature [K]',
    'rotational_speed_rpm': 'Rotational speed [rpm]',
    'torque_nm': 'Torque [Nm]',
    'tool_wear_min': 'Tool wear [min]',
}

