"""
Auth endpoints: register, login, me, list users, change role.

POST /api/v1/auth/register  — create account (default role: guest)
POST /api/v1/auth/login     — returns JWT token
GET  /api/v1/auth/me        — current user info
GET  /api/v1/auth/users     — list all users (admin only)
PUT  /api/v1/auth/users/{id}/role  — change role (admin only)
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, EmailStr
from sqlalchemy.orm import Session

from src.database.connection import get_db
from src.database.models import ALL_ROLES, ROLE_GUEST, User
from src.database.repository import UserRepository
from src.security.dependencies import get_current_user, require_admin
from src.security.jwt import create_access_token, hash_password, verify_password

router = APIRouter()


# ── schemas ───────────────────────────────────────────────────────────────────

class RegisterRequest(BaseModel):
    email: str
    password: str
    role: str = ROLE_GUEST


class LoginRequest(BaseModel):
    email: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: str
    email: str


class UserOut(BaseModel):
    id: str
    email: str
    role: str
    is_active: bool


class ChangeRoleRequest(BaseModel):
    role: str


# ── endpoints ─────────────────────────────────────────────────────────────────

@router.post("/register", response_model=TokenResponse, status_code=201)
def register(request: RegisterRequest, db: Session = Depends(get_db)) -> TokenResponse:
    repo = UserRepository(db)
    if repo.find_by_email(request.email):
        raise HTTPException(status_code=400, detail="Email already registered")

    role = request.role if request.role in ALL_ROLES else ROLE_GUEST
    user = repo.create(
        email=request.email,
        hashed_password=hash_password(request.password),
        role=role,
    )
    token = create_access_token(user.id, user.email, user.role)
    return TokenResponse(access_token=token, role=user.role, email=user.email)


@router.post("/login", response_model=TokenResponse)
def login(request: LoginRequest, db: Session = Depends(get_db)) -> TokenResponse:
    repo = UserRepository(db)
    user = repo.find_by_email(request.email)
    if not user or not verify_password(request.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password",
        )
    if not user.is_active:
        raise HTTPException(status_code=403, detail="Account disabled")

    token = create_access_token(user.id, user.email, user.role)
    return TokenResponse(access_token=token, role=user.role, email=user.email)


@router.get("/me", response_model=UserOut)
def me(current_user: User = Depends(get_current_user)) -> UserOut:
    return UserOut(
        id=current_user.id,
        email=current_user.email,
        role=current_user.role,
        is_active=current_user.is_active,
    )


@router.get("/users", response_model=list[UserOut])
def list_users(
    _: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> list[UserOut]:
    users = UserRepository(db).list_all()
    return [UserOut(id=u.id, email=u.email, role=u.role, is_active=u.is_active) for u in users]


@router.put("/users/{user_id}/role", response_model=UserOut)
def change_role(
    user_id: str,
    request: ChangeRoleRequest,
    _: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> UserOut:
    if request.role not in ALL_ROLES:
        raise HTTPException(status_code=400, detail=f"Invalid role. Must be one of {ALL_ROLES}")
    repo = UserRepository(db)
    user = repo.update_role(user_id, request.role)
    if user is None:
        raise HTTPException(status_code=404, detail="User not found")
    return UserOut(id=user.id, email=user.email, role=user.role, is_active=user.is_active)
