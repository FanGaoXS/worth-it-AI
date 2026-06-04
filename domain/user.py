from pydantic import BaseModel, Field


class UserProfile(BaseModel):
    user_id: str
    consumption_level: str = Field(default="追求性价比")
    core_concern: str = Field(default="实用省心")
    role_identity: str = Field(default="普通用户")
