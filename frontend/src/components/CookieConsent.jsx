import React, { useState, useEffect } from 'react';

const COOKIE_KEY = 'cookie_consent';

const CookieConsent = () => {
  const [visible, setVisible] = useState(false);

  useEffect(() => {
    if (!localStorage.getItem(COOKIE_KEY)) setVisible(true);
  }, []);

  const accept = () => { localStorage.setItem(COOKIE_KEY, 'all'); setVisible(false); };
  const reject = () => { localStorage.setItem(COOKIE_KEY, 'essential'); setVisible(false); };

  if (!visible) return null;

  return (
    <div className="cookie-banner">
      <div className="cookie-content">
        <span className="cookie-icon">🍪</span>
        <p>
          We use cookies to improve your experience, remember your session,
          and analyse usage patterns.
        </p>
      </div>
      <div className="cookie-actions">
        <button className="btn btn-secondary btn-sm" onClick={reject}>Reject Non-Essential</button>
        <button className="btn btn-primary btn-sm" onClick={accept}>Accept All</button>
      </div>
    </div>
  );
};

export default CookieConsent;
