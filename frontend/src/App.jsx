import React from 'react';
import { BrowserRouter as Router, Routes, Route, Navigate } from 'react-router-dom';
import { AuthProvider } from './context/AuthContext';
import ProtectedRoute from './components/ProtectedRoute';
import Navbar from './components/Navbar';
import CookieConsent from './components/CookieConsent';
import Home from './pages/Home';
import Diagnosis from './pages/Diagnosis';
import History from './pages/History';
import Login from './pages/Login';
import Signup from './pages/Signup';
import './index.css';

function App() {
  return (
    <AuthProvider>
      <Router>
        <div className="app-layout">
          <Navbar />
          <main className="main-viewport">
            <Routes>
              {/* Public routes */}
              <Route path="/login"  element={<Login />} />
              <Route path="/signup" element={<Signup />} />

              {/* Protected routes */}
              <Route path="/home"      element={<ProtectedRoute><Home /></ProtectedRoute>} />
              <Route path="/diagnosis" element={<ProtectedRoute><Diagnosis /></ProtectedRoute>} />
              <Route path="/history"   element={<ProtectedRoute><History /></ProtectedRoute>} />

              {/* Default redirect */}
              <Route path="*" element={<Navigate to="/login" replace />} />
            </Routes>
          </main>
          <CookieConsent />
        </div>
      </Router>
    </AuthProvider>
  );
}

export default App;
