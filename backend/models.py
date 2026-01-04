from pydantic import BaseModel, HttpUrl
from typing import List

class MusicRequest(BaseModel):
    urls: List[HttpUrl]
    
class TaskStatus(BaseModel):
    task_id: str
    status: str
    message: str = ""