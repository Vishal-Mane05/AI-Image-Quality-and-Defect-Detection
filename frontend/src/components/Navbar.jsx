import React from 'react';
import { Activity, Sparkles } from 'lucide-react';

export default function Navbar({ activeTab, setActiveTab }) {
  return (
    <header style={{
      borderBottom: '1px solid var(--border-color)',
      background: 'rgba(11, 15, 25, 0.8)',
      backdropFilter: 'blur(12px)',
      position: 'sticky',
      top: 0,
      zIndex: 50
    }}>
      <div className="container" style={{
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between',
        height: '70px'
      }}>
        {/* Brand Logo */}
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
          <div style={{
            width: '40px',
            height: '40px',
            borderRadius: 'var(--radius-md)',
            background: 'linear-gradient(135deg, var(--accent-primary), var(--accent-cyan))',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            boxShadow: 'var(--shadow-glow)'
          }}>
            <Sparkles size={22} color="#fff" />
          </div>
          <div>
            <h1 style={{ fontSize: '1.15rem', fontWeight: 700, letterSpacing: '-0.02em' }}>
              QualiSight <span style={{ color: 'var(--accent-cyan)', fontSize: '0.85rem', fontWeight: 600 }}>AI</span>
            </h1>
            <p style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Image Quality & Defect Intelligence</p>
          </div>
        </div>

        {/* Navigation Tabs */}
        <nav style={{ display: 'flex', gap: '0.5rem', background: 'rgba(255,255,255,0.03)', padding: '4px', borderRadius: 'var(--radius-md)', border: '1px solid var(--border-color)' }}>
          <button
            id="tab-analyze-btn"
            onClick={() => setActiveTab('analyze')}
            style={{
              padding: '8px 18px',
              borderRadius: 'var(--radius-sm)',
              fontSize: '0.875rem',
              fontWeight: 600,
              color: activeTab === 'analyze' ? '#fff' : 'var(--text-secondary)',
              background: activeTab === 'analyze' ? 'var(--accent-primary)' : 'transparent',
              boxShadow: activeTab === 'analyze' ? '0 2px 10px rgba(99,102,241,0.4)' : 'none'
            }}
          >
            Live Analysis
          </button>
          <button
            id="tab-history-btn"
            onClick={() => setActiveTab('history')}
            style={{
              padding: '8px 18px',
              borderRadius: 'var(--radius-sm)',
              fontSize: '0.875rem',
              fontWeight: 600,
              color: activeTab === 'history' ? '#fff' : 'var(--text-secondary)',
              background: activeTab === 'history' ? 'var(--accent-primary)' : 'transparent',
              boxShadow: activeTab === 'history' ? '0 2px 10px rgba(99,102,241,0.4)' : 'none'
            }}
          >
            History & Audits
          </button>
        </nav>
      </div>
    </header>
  );
}
