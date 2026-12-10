"""HTTP flows for auth: login, register, logout, role guards."""

from __future__ import annotations

import re
import uuid

import pytest

from app.routers.workbench import wb_store
from app.services.workbench.auth import register_user, verify_password


def _email(kind: str) -> str:
    return f"http-{kind}-{uuid.uuid4().hex[:8]}@example.com"


def _csrf_token(client, path: str) -> str:
    response = client.get(path)
    match = re.search(r'name="csrf_token" value="([^"]+)"', response.text)
    assert match, f"no csrf token on {path} (status {response.status_code})"
    return match.group(1)


def _logout(client) -> None:
    client.get("/logout", follow_redirects=True)


@pytest.fixture
def fresh_emails():
    return {
        "admin": _email("admin"),
        "user": _email("user"),
        "user2": _email("user2"),
    }


@pytest.fixture
def admin(client, app, fresh_emails):
    return register_user(wb_store(app), fresh_emails["admin"], "Sup3rSecret!", role="admin")


@pytest.fixture
def user(client, app, fresh_emails):
    return register_user(wb_store(app), fresh_emails["user"], "J@2026secret", role="user")


# --------------------------------------------------------------------- pages


def test_login_page_renders(client):
    response = client.get("/login")
    assert response.status_code == 200
    html = response.text
    assert "Sign in" in html
    assert "Model Workbench" in html
    assert _csrf_token(client, "/login")


def test_register_page_renders(client):
    response = client.get("/user/register")
    assert response.status_code == 200
    assert "Create an account" in response.text


def test_logout_redirects_to_login(client):
    response = client.get("/logout", follow_redirects=True)
    assert response.status_code == 200
    assert response.url.path == "/login"


def test_guarded_pages_redirect_to_login(client):
    _logout(client)
    assert client.get("/admin/", follow_redirects=False).status_code == 302
    assert client.get("/user/", follow_redirects=False).status_code == 302


# ------------------------------------------------------------------ login


def test_bad_credentials_returns_400(client, app, fresh_emails):
    response = client.post(
        "/login",
        data={"email": fresh_emails["admin"], "password": "nope", "csrf_token": _csrf_token(client, "/login")},
        follow_redirects=False,
    )
    assert response.status_code == 400
    assert "Invalid email or password" in response.text


def test_login_missing_fields_rejected(client, app, fresh_emails):
    response = client.post(
        "/login",
        data={"email": fresh_emails["admin"], "csrf_token": _csrf_token(client, "/login")},
        follow_redirects=False,
    )
    assert response.status_code == 302


def test_login_redirects_admin_to_admin_home(client, app, admin):
    _logout(client)
    response = client.post(
        "/login",
        data={"email": admin["email"], "password": "Sup3rSecret!", "csrf_token": _csrf_token(client, "/login")},
        follow_redirects=True,
    )
    assert response.status_code == 200
    assert response.url.path == "/admin/"
    assert "session" in client.cookies
    assert client.get("/admin/", follow_redirects=False).status_code == 200
    _logout(client)


def test_login_redirects_user_to_user_home(client, app, user):
    _logout(client)
    response = client.post(
        "/login",
        data={"email": user["email"], "password": "J@2026secret", "csrf_token": _csrf_token(client, "/login")},
        follow_redirects=True,
    )
    assert response.url.path == "/user/"
    assert "session" in client.cookies
    assert client.get("/user/", follow_redirects=False).status_code == 200
    _logout(client)


# ----------------------------------------------------------------- register


def test_register_flow_creates_user(client, app, fresh_emails):
    _logout(client)
    response = client.post(
        "/user/register",
        data={
            "email": fresh_emails["user2"],
            "password": "User2@2026!",
            "confirm_password": "User2@2026!",
            "csrf_token": _csrf_token(client, "/user/register"),
        },
        follow_redirects=True,
    )
    assert response.status_code == 200
    assert response.url.path == "/user/"
    created = wb_store(app).get_user(email=fresh_emails["user2"])
    assert created is not None
    assert created["role"] == "user"
    _logout(client)


def test_register_password_mismatch_rejected(client, app):
    _logout(client)
    email = _email("user")
    response = client.post(
        "/user/register",
        data={
            "email": email,
            "password": "Password1!",
            "confirm_password": "Different!",
            "csrf_token": _csrf_token(client, "/user/register"),
        },
        follow_redirects=False,
    )
    assert response.status_code == 302
    assert wb_store(app).get_user(email=email) is None


def test_register_duplicate_email_rejected(client, app, admin):
    _logout(client)
    response = client.post(
        "/user/register",
        data={
            "email": admin["email"],
            "password": "Another123!",
            "confirm_password": "Another123!",
            "csrf_token": _csrf_token(client, "/user/register"),
        },
        follow_redirects=False,
    )
    assert response.status_code == 302
    updated = wb_store(app).get_user(email=admin["email"])
    assert updated is not None
    assert verify_password("Sup3rSecret!", updated["password_hash"])


# --------------------------------------------------------------------- roles


def test_user_cannot_access_admin_pages(client, user):
    _logout(client)
    client.post(
        "/login",
        data={"email": user["email"], "password": "J@2026secret", "csrf_token": _csrf_token(client, "/login")},
        follow_redirects=True,
    )
    response = client.get("/admin/", follow_redirects=False)
    assert response.status_code == 302
    _logout(client)


def test_user_flow_pages_render(client, user):
    _logout(client)
    client.post(
        "/login",
        data={"email": user["email"], "password": "J@2026secret", "csrf_token": _csrf_token(client, "/login")},
        follow_redirects=True,
    )
    for path in ("/user/", "/user/predict", "/user/results", "/user/performances", "/user/graphs"):
        response = client.get(path)
        assert response.status_code == 200, f"{path} -> {response.status_code}"
    _logout(client)


def test_admin_flow_pages_render(client, app, admin, fresh_emails):
    _logout(client)
    client.post(
        "/login",
        data={"email": admin["email"], "password": "Sup3rSecret!", "csrf_token": _csrf_token(client, "/login")},
        follow_redirects=True,
    )
    datasets = wb_store(app).all_datasets()
    preprocess_paths = [f"/admin/preprocess/{ds['id']}" for ds in datasets[:2]]
    for path in (
        "/admin/", "/admin/upload", "/admin/datasets",
        "/admin/preprocess",
        *preprocess_paths,
        "/admin/train", "/admin/test", "/admin/results", "/admin/graphs",
        "/admin/users", "/admin/history", "/admin/predictions",
    ):
        response = client.get(path)
        assert response.status_code == 200, f"{path} -> {response.status_code}"
    _logout(client)


def test_user_can_predict_on_admin_trained_model(client, app, admin, user, tmp_path):
    """Verify that regular users can execute inference using models trained by Admin."""
    from app.services.workbench.pipeline import generate_synthetic_dataset, train_model

    store = wb_store(app)
    upload_dir = tmp_path / "uploads"
    ds = generate_synthetic_dataset(store, upload_dir, admin["id"], name="Test Clinical Encounters", n_rows=50)
    training = train_model(store, upload_dir, ds["id"], admin["id"], model_key="random_forest")

    _logout(client)
    client.post(
        "/login",
        data={"email": user["email"], "password": "J@2026secret", "csrf_token": _csrf_token(client, "/login")},
        follow_redirects=True,
    )
    sample_csv = "feature_0,feature_1,feature_2,feature_3,feature_4,feature_5\n0.1,0.2,0.3,0.4,0.5,0.6\n-0.1,-0.2,-0.3,-0.4,-0.5,-0.6"
    resp = client.post(
        "/user/predict",
        data={
            "csrf_token": _csrf_token(client, "/user/predict"),
            "training_id": str(training["id"]),
            "mode": "paste",
            "pasted_csv": sample_csv,
        },
        follow_redirects=True,
    )
    assert resp.status_code == 200
    assert "View Results" in resp.text

    assert client.get("/user/results").status_code == 200
    assert client.get("/user/performances").status_code == 200
    assert client.get("/user/graphs").status_code == 200
    _logout(client)
