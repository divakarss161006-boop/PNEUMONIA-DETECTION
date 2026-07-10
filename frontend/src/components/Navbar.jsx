import React, { useState } from 'react';
import { Link, useLocation, useNavigate } from 'react-router-dom';
import { useAuth } from '../context/AuthContext';

const Navbar = () => {
  const { user, logout } = useAuth();
  const location = useLocation();
  const navigate  = useNavigate();
  const [menuOpen, setMenuOpen] = useState(false);

  const isActive = (path) => location.pathname === path ? 'nav-link active' : 'nav-link';

  const handleLogout = () => {
    logout();
    navigate('/login');
  };

  return (
    <header className="top-nav">
      <Link to={user ? '/home' : '/'} className="nav-logo">
        <span className="logo-icon">🫁</span> DetectAI
      </Link>

      {user && (
        <nav className="nav-links">
          <Link to="/home"      className={isActive('/home')}>Home</Link>
          <Link to="/diagnosis" className={isActive('/diagnosis')}>Diagnosis</Link>
          <Link to="/history"   className={isActive('/history')}>History</Link>
        </nav>
      )}

      <div className="nav-right">
        {user ? (
          <div className="user-menu-wrap">
            <button className="user-avatar-btn" onClick={() => setMenuOpen(o => !o)}>
              <span className="avatar-circle">{user.name.charAt(0).toUpperCase()}</span>
              <span className="user-name-nav">{user.name.split(' ')[0]}</span>
              <span className="chevron">▾</span>
            </button>
            {menuOpen && (
              <div className="dropdown-menu">
                <div className="dropdown-header">
                  <strong>{user.name}</strong>
                  <small>{user.email}</small>
                </div>
                <hr className="dropdown-divider" />
                <button className="dropdown-item danger" onClick={handleLogout}>
                  ⎋ &nbsp;Sign Out
                </button>
              </div>
            )}
          </div>
        ) : (
          <div className="auth-nav-btns">
            <Link to="/login"  className="btn btn-ghost btn-sm">Log In</Link>
            <Link to="/signup" className="btn btn-primary btn-sm">Sign Up</Link>
          </div>
        )}
      </div>
    </header>
  );
};

export default Navbar;
