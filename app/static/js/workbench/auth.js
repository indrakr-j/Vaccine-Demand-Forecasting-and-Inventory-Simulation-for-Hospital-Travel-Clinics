/**
 * Model Workbench Authentication Interactive Engine.
 * Handles role switching, instant demo credential autofilling, and password visibility.
 * Complies strictly with Content-Security-Policy (external script execution).
 */

'use strict';

document.documentElement.style.opacity = '';
document.body.classList.remove('wb-theme-loading');

function initAuthPage() {
  const roleTabsContainer = document.getElementById('roleTabs');
  const tabAdmin = document.getElementById('tabAdmin');
  const tabUser = document.getElementById('tabUser');
  const emailInput = document.getElementById('email');
  const passInput = document.getElementById('password');
  const loginBtnText = document.getElementById('loginBtnText');
  const fillAdminBtn = document.getElementById('fillAdminCreds');
  const fillUserBtn = document.getElementById('fillUserCreds');
  const fillGenericBtn = document.getElementById('fillDemoCreds');

  const ADMIN_CREDS = {
    email: 'admin@vwplat.local',
    pass: 'ChangeMe@2026',
    btnText: 'Sign in as Administrator'
  };

  const USER_CREDS = {
    email: 'user@hospital.local',
    pass: 'ChangeMe@2026',
    btnText: 'Sign in as Clinician User'
  };

  let activeRole = 'admin';
  if (roleTabsContainer && roleTabsContainer.dataset.preferredRole) {
    activeRole = roleTabsContainer.dataset.preferredRole === 'user' ? 'user' : 'admin';
  } else {
    const urlParams = new URLSearchParams(window.location.search);
    if (urlParams.get('role') === 'user' || window.location.pathname.includes('/user/')) {
      activeRole = 'user';
    }
  }

  function setFieldValue(input, value) {
    if (!input) return;
    input.value = value;
    input.dispatchEvent(new Event('input', { bubbles: true }));
    input.dispatchEvent(new Event('change', { bubbles: true }));
  }

  function applyRole(role, fillValues = true) {
    activeRole = role;
    const creds = role === 'admin' ? ADMIN_CREDS : USER_CREDS;

    if (tabAdmin && tabUser) {
      if (role === 'admin') {
        tabAdmin.classList.add('is-active');
        tabUser.classList.remove('is-active');
      } else {
        tabUser.classList.add('is-active');
        tabAdmin.classList.remove('is-active');
      }
    }

    if (loginBtnText) {
      loginBtnText.textContent = creds.btnText;
    }

    if (fillValues && emailInput && passInput) {
      setFieldValue(emailInput, creds.email);
      setFieldValue(passInput, creds.pass);
    }
  }

  if (tabAdmin) {
    tabAdmin.addEventListener('click', () => applyRole('admin', true));
  }

  if (tabUser) {
    tabUser.addEventListener('click', () => applyRole('user', true));
  }

  // Autofill button for Admin
  if (fillAdminBtn) {
    fillAdminBtn.addEventListener('click', (e) => {
      e.preventDefault();
      applyRole('admin', false);
      setFieldValue(emailInput, ADMIN_CREDS.email);
      setFieldValue(passInput, ADMIN_CREDS.pass);

      const orig = fillAdminBtn.textContent;
      fillAdminBtn.textContent = '✓ Autofilled!';
      fillAdminBtn.style.background = '#059669';
      fillAdminBtn.style.color = '#ffffff';
      setTimeout(() => {
        fillAdminBtn.textContent = orig;
        fillAdminBtn.style.background = '';
        fillAdminBtn.style.color = '';
      }, 1200);
    });
  }

  // Autofill button for Clinician User
  if (fillUserBtn) {
    fillUserBtn.addEventListener('click', (e) => {
      e.preventDefault();
      applyRole('user', false);
      setFieldValue(emailInput, USER_CREDS.email);
      setFieldValue(passInput, USER_CREDS.pass);

      const orig = fillUserBtn.textContent;
      fillUserBtn.textContent = '✓ Autofilled!';
      fillUserBtn.style.background = '#2563eb';
      fillUserBtn.style.color = '#ffffff';
      setTimeout(() => {
        fillUserBtn.textContent = orig;
        fillUserBtn.style.background = '';
        fillUserBtn.style.color = '';
      }, 1200);
    });
  }

  // Generic fallback autofill button
  if (fillGenericBtn) {
    fillGenericBtn.addEventListener('click', (e) => {
      e.preventDefault();
      const creds = activeRole === 'admin' ? ADMIN_CREDS : USER_CREDS;
      setFieldValue(emailInput, creds.email);
      setFieldValue(passInput, creds.pass);
    });
  }

  // Password visibility toggle
  document.querySelectorAll('.wb-toggle-password').forEach((toggleBtn) => {
    toggleBtn.addEventListener('click', (e) => {
      e.preventDefault();
      const targetId = toggleBtn.dataset.target || 'password';
      const input = document.getElementById(targetId);
      if (!input) return;
      if (input.type === 'password') {
        input.type = 'text';
        toggleBtn.textContent = 'Hide';
      } else {
        input.type = 'password';
        toggleBtn.textContent = 'Show';
      }
    });
  });

  // Smooth enter-to-submit on inputs
  document.querySelectorAll('form').forEach((form) => {
    form.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' && event.target.tagName === 'INPUT') {
        event.preventDefault();
        form.querySelector('button[type="submit"]')?.click();
      }
    });
  });

  // Apply initial role and fill fields if on login page
  if (loginBtnText || roleTabsContainer) {
    applyRole(activeRole, true);
  }
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', initAuthPage);
} else {
  initAuthPage();
}
