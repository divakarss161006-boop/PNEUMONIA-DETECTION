import React, { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { useAuth } from '../context/AuthContext';

const SEVERITY_COLOR = {
  normal:   'badge-low',
  early:    'badge-medium',
  advanced: 'badge-high',
};
const SEVERITY_ICON = { normal: '🟢', early: '🟡', advanced: '🔴' };

const History = () => {
  const { user } = useAuth();
  const navigate  = useNavigate();
  const [items, setItems]     = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError]     = useState('');

  useEffect(() => {
    const fetchHistory = async () => {
      try {
        const res  = await fetch('http://localhost:8000/history', {
          headers: { Authorization: `Bearer ${user.token}` },
        });
        if (!res.ok) throw new Error('Failed to load history');
        const data = await res.json();
        setItems(data);
      } catch {
        setError('Could not load history. Try again later.');
      } finally {
        setLoading(false);
      }
    };
    fetchHistory();
  }, [user.token]);

  const fmt = (ts) => {
    const d = new Date(ts + 'Z');
    return d.toLocaleDateString('en-GB', { day: '2-digit', month: 'short', year: 'numeric' })
      + ' · '
      + d.toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit' });
  };

  const handleDelete = async (e, id) => {
    e.stopPropagation();
    if (!window.confirm('Are you sure you want to delete this record?')) return;
    try {
      const res = await fetch(`http://localhost:8000/history/${id}`, {
        method:  'DELETE',
        headers: { Authorization: `Bearer ${user.token}` },
      });
      if (res.ok) {
        setItems(prev => prev.filter(it => it.id !== id));
      } else {
        alert('Failed to delete the record.');
      }
    } catch {
      alert('Error connecting to the server.');
    }
  };

  return (
    <div className="history-container">
      <div className="history-header">
        <h2>Analysis History</h2>
        <p>All previous diagnoses linked to your account.</p>
        <button className="btn btn-primary btn-sm" onClick={() => navigate('/diagnosis')}>
          + New Analysis
        </button>
      </div>

      {loading && (
        <div className="loading-card card">
          <div className="spinner" />
          <p>Loading your history…</p>
        </div>
      )}

      {error && <div className="error-message">{error}</div>}

      {!loading && !error && items.length === 0 && (
        <div className="empty-history card">
          <span className="empty-icon">📂</span>
          <h3>No analyses yet</h3>
          <p>Run your first diagnosis to see it here.</p>
          <button className="btn btn-primary" onClick={() => navigate('/diagnosis')}>
            Start First Diagnosis
          </button>
        </div>
      )}

      {!loading && items.length > 0 && (
        <div className="history-list">
          {items.map((item, i) => (
            <div className="history-item card fadeIn" key={item.id}
                 style={{ animationDelay: `${i * 0.05}s` }}>
              <div className="history-item-main">
                <button className="delete-btn" title="Delete record" onClick={(e) => handleDelete(e, item.id)}>
                  🗑️
                </button>
                <div className="history-patient">
                  <span className="h-patient-label">Patient</span>
                  <span className="h-patient-name">{item.patient_name || "Unnamed Patient"}</span>
                </div>
                <div className="history-result">
                  <span className={`risk-badge ${SEVERITY_COLOR[item.severity]}`}>
                    {SEVERITY_ICON[item.severity]} {item.risk_level}
                  </span>
                  <span className="h-diagnosis">{item.result}</span>
                </div>
                <div className="history-meta">
                  <span className="h-confidence">{item.confidence}% confidence</span>
                  <span className="h-time">{fmt(item.timestamp)}</span>
                </div>
              </div>
              <div className="history-explanation">
                <span className="explanation-text">{item.explanation}</span>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
};

export default History;
