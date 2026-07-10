import React, { useState, useRef } from 'react';
import { useAuth } from '../context/AuthContext';

const SEVERITY_CONFIG = {
  normal:   { label: 'NORMAL',             risk: 'Low Risk',    boxClass: 'box-success', badgeClass: 'badge-low',    barClass: 'bar-success', icon: '🟢' },
  early:    { label: 'EARLY PNEUMONIA',    risk: 'Medium Risk', boxClass: 'box-warning', badgeClass: 'badge-medium', barClass: 'bar-warning', icon: '🟡' },
  advanced: { label: 'ADVANCED PNEUMONIA', risk: 'High Risk',   boxClass: 'box-danger',  badgeClass: 'badge-high',   barClass: 'bar-danger',  icon: '🔴' },
};

const Diagnosis = () => {
  const { user } = useAuth();
  const [patientName, setPatientName] = useState('');
  const [file, setFile]               = useState(null);
  const [previewUrl, setPreviewUrl]   = useState(null);
  const [loading, setLoading]         = useState(false);
  const [result, setResult]           = useState(null);
  const [error, setError]             = useState('');
  const fileInputRef                  = useRef(null);

  const handleFile = (f) => {
    if (f && f.type.startsWith('image/')) {
      setFile(f);
      setPreviewUrl(URL.createObjectURL(f));
      setError('');
    } else {
      setError('Please upload a valid image file (JPG, PNG).');
    }
  };
  const onDrop     = (e) => { e.preventDefault(); if (e.dataTransfer.files?.length) handleFile(e.dataTransfer.files[0]); };
  const onDragOver = (e) => e.preventDefault();

  const handleRunAnalysis = async () => {
    if (!file || !patientName.trim()) return;
    setLoading(true); setError('');
    const formData = new FormData();
    formData.append('file', file);
    formData.append('patient_name', patientName.trim());
    try {
      const res  = await fetch('http://localhost:8000/analyze', {
        method:  'POST',
        headers: { Authorization: `Bearer ${user.token}` },
        body:    formData,
      });
      if (!res.ok) { const d = await res.json(); setError(d.detail || 'Analysis failed'); return; }
      const data = await res.json();
      if (data.error) setError(data.error);
      else            setResult({ ...data, patientName: patientName.trim() });
    } catch {
      setError('Error connecting to the analysis server. Make sure it is running on port 8000.');
    } finally {
      setLoading(false);
    }
  };

  const handleReset = () => { setFile(null); setPreviewUrl(null); setResult(null); setError(''); setPatientName(''); };
  const handleDownload = () => {
    if (!result?.gradcam_image) return;
    const a = document.createElement('a');
    a.href = result.gradcam_image;
    a.download = `gradcam_${result.patientName.replace(/\s+/g, '_')}.png`;
    a.click();
  };

  const cfg          = result ? SEVERITY_CONFIG[result.severity] ?? SEVERITY_CONFIG.normal : null;
  const normalProb   = result ? result.normal_prob   : 0;
  const earlyBar     = result ? (result.severity === 'early'    ? result.pneumonia_prob : 0) : 0;
  const advancedBar  = result ? (result.severity === 'advanced' ? result.pneumonia_prob : 0) : 0;
  const canRun       = file && patientName.trim() && !loading;

  return (
    <div className="diagnosis-container">
      <div className="diagnosis-header">
        <h2>Medical AI Analysis</h2>
        <p>Comprehensive radiograph evaluation with severity staging.</p>
      </div>

      {/* Input Panel */}
      <div className="input-panel card">
        <div className="input-group">
          <label htmlFor="patientName">Patient Name <span className="text-danger">*</span></label>
          <input id="patientName" type="text" className="form-control"
            placeholder="Enter patient name..." value={patientName}
            onChange={e => setPatientName(e.target.value)} disabled={loading || !!result} />
        </div>

        {!result && (
          <>
            <div className="dropzone" onDrop={onDrop} onDragOver={onDragOver}
                 onClick={() => fileInputRef.current.click()}>
              {previewUrl
                ? <img src={previewUrl} alt="Preview" className="preview-image" />
                : <div className="dropzone-text">
                    <div className="upload-icon">⬆ Upload X-Ray</div>
                    <p>Drag & drop chest X-ray or click to browse</p>
                    <p className="dim-text">Supported: JPG, PNG</p>
                  </div>}
              <input type="file" ref={fileInputRef} onChange={e => handleFile(e.target.files[0])}
                     style={{ display: 'none' }} accept="image/*" />
            </div>
            {error && <div className="error-message">{error}</div>}
            <div className="action-row">
              <button className="btn btn-primary run-btn" onClick={handleRunAnalysis} disabled={!canRun}>
                {loading ? 'Processing…' : 'Run AI Diagnosis'}
              </button>
            </div>
          </>
        )}
      </div>

      {loading && (
        <div className="loading-card card">
          <div className="spinner" />
          <h3>Analyzing X-Ray…</h3>
          <p>Running localized pneumonia severity detection.</p>
        </div>
      )}

      {result && cfg && (
        <div className="analysis-card card fadeIn">
          {/* Summary row */}
          <div className="result-summary">
            <div className="patient-row">
              <span className="patient-label">Patient</span>
              <span className="patient-name">{result.patientName}</span>
            </div>
            <div className="summary-badges">
              <div className="summary-item">
                <span className="summary-sub">Diagnosis</span>
                <span className={`diagnosis-label ${cfg.badgeClass}`}>{cfg.icon} {result.result}</span>
              </div>
              <div className="summary-item">
                <span className="summary-sub">Risk Level</span>
                <span className={`risk-badge ${cfg.badgeClass}`}>{result.risk_level}</span>
              </div>
              <div className="summary-item">
                <span className="summary-sub">Confidence</span>
                <span className="confidence-value">{result.confidence.toFixed(1)}%</span>
              </div>
              <div className="summary-item">
                <span className="summary-sub">Severity Score</span>
                <span className="confidence-value">{result.severity_score.toFixed(1)}</span>
              </div>
            </div>
          </div>

          {/* Probability bars */}
          <div className="prediction-bars">
            <h4 className="bars-title">Probability Distribution</h4>
            {[['🟢 Normal', normalProb, 'bar-success'], ['🟡 Suspected Pneumonia', earlyBar, 'bar-warning'], ['🔴 Advanced Pneumonia', advancedBar, 'bar-danger']].map(([label, val, cls]) => (
              <div className="bar-group" key={label}>
                <div className="bar-labels"><span>{label}</span><span>{val.toFixed(1)}%</span></div>
                <div className="progress-bg">
                  <div className={`progress-fill ${cls}`} style={{ width: `${val}%` }} />
                </div>
              </div>
            ))}
          </div>

          {/* Image panel */}
          <div className="images-panel">
            {[['Original X-ray', result.original_image], ['Lung Segmentation', result.lung_segmentation_image], ['AI Pneumonia Detection', result.gradcam_image]].map(([lbl, src]) => (
              <div className="image-col" key={lbl}>
                <img src={src} alt={lbl} />
                <p className="image-label">{lbl}</p>
              </div>
            ))}
          </div>

          {/* Explanation */}
          <div className="explanation-section">
            <h3>AI Visual Explanation</h3>
            <div className={`message-box ${cfg.boxClass}`}>
              <strong>{cfg.icon} {result.risk_level}:</strong> {result.explanation}
            </div>
          </div>

          {/* Actions */}
          <div className="action-row result-actions">
            <button className="btn btn-secondary" onClick={handleReset}>New Analysis</button>
            {result.severity !== 'normal' && (
              <button className="btn btn-primary" onClick={handleDownload}>⭳ Download Grad-CAM</button>
            )}
          </div>
        </div>
      )}
    </div>
  );
};

export default Diagnosis;
