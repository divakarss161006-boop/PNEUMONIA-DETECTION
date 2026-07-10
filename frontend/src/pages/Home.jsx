import React from 'react';
import { useNavigate } from 'react-router-dom';
import { useAuth } from '../context/AuthContext';

const FEATURES = [
  { icon: '🔬', title: 'High Accuracy', desc: 'Ensemble ResNet50 & Attention CNN for reliable pneumonia screening.' },
  { icon: '🌡️', title: 'Severity Staging', desc: 'Classifies Normal, Early, or Advanced pneumonia risk levels.' },
  { icon: '🗺️', title: 'Grad-CAM Heatmap', desc: 'Localized visual explanation highlighting infection regions.' },
  { icon: '📋', title: 'Personal History', desc: 'All your analyses saved securely and accessible anytime.' },
];

const Home = () => {
  const navigate = useNavigate();
  const { user } = useAuth();

  return (
    <div className="home-container">
      <div className="hero-section">
        <div className="icon-wrapper">🫁</div>
        <h1>Welcome back, <span className="hero-name">{user?.name?.split(' ')[0]}</span></h1>
        <p className="subtitle">
          Upload a chest X-ray and receive instant AI-powered pneumonia severity analysis
          with visual Grad-CAM explanation.
        </p>
        <div className="hero-actions">
          <button className="btn btn-primary btn-large" onClick={() => navigate('/diagnosis')}>
            Start Diagnosis
          </button>
          <button className="btn btn-ghost btn-large" onClick={() => navigate('/history')}>
            View History
          </button>
        </div>
      </div>

      <div className="features-grid">
        {FEATURES.map(f => (
          <div className="feature-card" key={f.title}>
            <span className="feature-icon">{f.icon}</span>
            <h3>{f.title}</h3>
            <p>{f.desc}</p>
          </div>
        ))}
      </div>
    </div>
  );
};

export default Home;
