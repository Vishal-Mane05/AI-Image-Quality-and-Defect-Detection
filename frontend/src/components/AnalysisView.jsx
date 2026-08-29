import React, { useState } from 'react';
import { 
  CheckCircle2, 
  AlertTriangle, 
  XCircle, 
  Layers, 
  Info, 
  Eye, 
  Sparkles, 
  BarChart3,
  Flame
} from 'lucide-react';

export default function AnalysisView({ data, previewUrl, onReset }) {
  const [showGradCam, setShowGradCam] = useState(true);

  if (!data) return null;

  const { quality_score, quality_label, issues, image_stats, explanation, filename } = data;

  // Determine badge styling by quality label
  const getBadgeStyle = (label) => {
    switch (label) {
      case 'ACCEPTABLE':
        return {
          color: 'var(--accent-emerald)',
          bg: 'rgba(16, 185, 129, 0.12)',
          border: 'rgba(16, 185, 129, 0.3)',
          icon: <CheckCircle2 size={20} />
        };
      case 'DEGRADED':
        return {
          color: 'var(--accent-amber)',
          bg: 'rgba(245, 158, 11, 0.12)',
          border: 'rgba(245, 158, 11, 0.3)',
          icon: <AlertTriangle size={20} />
        };
      case 'DEFECTIVE':
      default:
        return {
          color: 'var(--accent-rose)',
          bg: 'rgba(244, 63, 94, 0.12)',
          border: 'rgba(244, 63, 94, 0.3)',
          icon: <XCircle size={20} />
        };
    }
  };

  const badge = getBadgeStyle(quality_label);

  const getSeverityBadge = (severity) => {
    switch (severity?.toLowerCase()) {
      case 'high':
        return { color: 'var(--accent-rose)', bg: 'rgba(244, 63, 94, 0.15)' };
      case 'medium':
        return { color: 'var(--accent-amber)', bg: 'rgba(245, 158, 11, 0.15)' };
      case 'low':
      default:
        return { color: 'var(--accent-cyan)', bg: 'rgba(6, 182, 212, 0.15)' };
    }
  };

  return (
    <div className="animate-fade-in" style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
      
      {/* Top Header Summary Card */}
      <div className="glass-panel analysis-header-card" style={{
        padding: '1.75rem',
        display: 'flex',
        flexWrap: 'wrap',
        alignItems: 'center',
        justifyContent: 'space-between',
        gap: '1.5rem'
      }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '1.5rem' }}>
          {/* Quality Score Circle / Gauge */}
          <div style={{
            width: '90px',
            height: '90px',
            borderRadius: '50%',
            background: `conic-gradient(${badge.color} ${quality_score * 3.6}deg, rgba(255,255,255,0.06) 0deg)`,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            padding: '7px'
          }}>
            <div style={{
              width: '100%',
              height: '100%',
              borderRadius: '50%',
              background: 'var(--bg-surface)',
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              justifyContent: 'center'
            }}>
              <span style={{ fontSize: '1.65rem', fontWeight: 800, color: badge.color, lineHeight: 1 }}>
                {quality_score}
              </span>
              <span style={{ fontSize: '0.65rem', color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                / 100
              </span>
            </div>
          </div>

          {/* Label and Filename */}
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem', marginBottom: '0.35rem' }}>
              <div style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: '0.4rem',
                padding: '4px 12px',
                borderRadius: 'var(--radius-sm)',
                background: badge.bg,
                border: `1px solid ${badge.border}`,
                color: badge.color,
                fontWeight: 700,
                fontSize: '0.875rem',
                letterSpacing: '0.04em'
              }}>
                {badge.icon}
                <span>{quality_label}</span>
              </div>
            </div>
            <p style={{ fontSize: '0.95rem', fontWeight: 600, color: 'var(--text-primary)' }}>
              {filename}
            </p>
            <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
              Analyzed via Multi-Layer Classical & Deep Learning Decision Pipeline
            </p>
          </div>
        </div>

        {/* Action Button */}
        <button
          onClick={onReset}
          style={{
            padding: '10px 20px',
            borderRadius: 'var(--radius-sm)',
            background: 'rgba(255,255,255,0.06)',
            color: 'var(--text-primary)',
            fontWeight: 600,
            fontSize: '0.875rem',
            border: '1px solid var(--border-color)'
          }}
          onMouseEnter={(e) => e.target.style.background = 'rgba(255,255,255,0.12)'}
          onMouseLeave={(e) => e.target.style.background = 'rgba(255,255,255,0.06)'}
        >
          Analyze Another Image
        </button>
      </div>

      {/* Main Grid: Image / Explainability Heatmap + Issue & Stats Breakdown */}
      <div className="analysis-grid" style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(360px, 1fr))', gap: '1.5rem' }}>
        
        {/* Left Column: Visual Preview & Grad-CAM */}
        <div className="glass-panel" style={{ padding: '1.5rem', display: 'flex', flexDirection: 'column', gap: '1rem' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <h3 style={{ fontSize: '1rem', fontWeight: 700, display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <Eye size={18} color="var(--accent-cyan)" />
              Visual Inspection & Grad-CAM
            </h3>
            {explanation?.gradcam_overlay && (
              <button
                id="toggle-gradcam-btn"
                onClick={() => setShowGradCam(!showGradCam)}
                style={{
                  padding: '5px 12px',
                  borderRadius: 'var(--radius-sm)',
                  fontSize: '0.75rem',
                  fontWeight: 600,
                  background: showGradCam ? 'var(--accent-primary)' : 'rgba(255,255,255,0.05)',
                  color: '#fff',
                  display: 'flex',
                  alignItems: 'center',
                  gap: '0.35rem'
                }}
              >
                <Flame size={14} />
                {showGradCam ? 'Heatmap: Active' : 'Heatmap: Hidden'}
              </button>
            )}
          </div>

          {/* Render Image with Overlay Toggle */}
          <div style={{
            width: '100%',
            height: '340px',
            borderRadius: 'var(--radius-md)',
            overflow: 'hidden',
            background: '#000',
            position: 'relative',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            border: '1px solid var(--border-color)'
          }}>
            <img
              src={(showGradCam && explanation?.gradcam_overlay) ? explanation.gradcam_overlay : (previewUrl || explanation?.gradcam_overlay)}
              alt="Uploaded Visual Inspection"
              style={{ width: '100%', height: '100%', objectFit: 'contain' }}
            />
            {explanation?.gradcam_overlay && showGradCam && (
              <div style={{
                position: 'absolute',
                bottom: '10px',
                right: '10px',
                background: 'rgba(0,0,0,0.75)',
                backdropFilter: 'blur(8px)',
                padding: '4px 10px',
                borderRadius: 'var(--radius-sm)',
                fontSize: '0.7rem',
                color: 'var(--accent-cyan)',
                fontWeight: 600,
                border: '1px solid rgba(6,182,212,0.3)'
              }}>
                Layer B CNN Grad-CAM Activation
              </div>
            )}
          </div>

          {/* CNN Defect Confidence Bar */}
          <div style={{
            padding: '1rem',
            background: 'rgba(255,255,255,0.02)',
            borderRadius: 'var(--radius-md)',
            border: '1px solid var(--border-color)'
          }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '0.4rem', fontSize: '0.85rem' }}>
              <span style={{ color: 'var(--text-secondary)' }}>CNN Structural Defect Score:</span>
              <span style={{ fontWeight: 700, color: (explanation?.cnn_defect_confidence > 0.5) ? 'var(--accent-rose)' : 'var(--accent-emerald)' }}>
                {(explanation?.cnn_defect_confidence * 100).toFixed(1)}%
              </span>
            </div>
            <div style={{ width: '100%', height: '6px', background: 'rgba(255,255,255,0.08)', borderRadius: '3px', overflow: 'hidden' }}>
              <div style={{
                width: `${Math.min(100, (explanation?.cnn_defect_confidence || 0) * 100)}%`,
                height: '100%',
                background: (explanation?.cnn_defect_confidence > 0.5) 
                  ? 'linear-gradient(90deg, var(--accent-amber), var(--accent-rose))'
                  : 'linear-gradient(90deg, var(--accent-emerald), var(--accent-cyan))',
                borderRadius: '3px',
                transition: 'width 0.4s ease'
              }} />
            </div>
          </div>
        </div>

        {/* Right Column: Detected Issues & Statistical Signals */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>
          
          {/* Detected Issues Card */}
          <div className="glass-panel" style={{ padding: '1.5rem' }}>
            <h3 style={{ fontSize: '1rem', fontWeight: 700, marginBottom: '1rem', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <AlertTriangle size={18} color="var(--accent-amber)" />
              Detected Quality Issues ({issues?.length || 0})
            </h3>

            {(!issues || issues.length === 0) ? (
              quality_label === 'ACCEPTABLE' ? (
                <div style={{
                  padding: '1.5rem',
                  borderRadius: 'var(--radius-md)',
                  background: 'rgba(16, 185, 129, 0.08)',
                  border: '1px solid rgba(16, 185, 129, 0.2)',
                  display: 'flex',
                  alignItems: 'center',
                  gap: '0.75rem',
                  color: 'var(--accent-emerald)'
                }}>
                  <CheckCircle2 size={20} />
                  <span style={{ fontSize: '0.9rem', fontWeight: 600 }}>No degradation or defect issues identified. Pristine visual quality.</span>
                </div>
              ) : (
                <div style={{
                  padding: '1.5rem',
                  borderRadius: 'var(--radius-md)',
                  background: 'rgba(245, 158, 11, 0.08)',
                  border: '1px solid rgba(245, 158, 11, 0.2)',
                  display: 'flex',
                  alignItems: 'center',
                  gap: '0.75rem',
                  color: 'var(--accent-amber)'
                }}>
                  <AlertTriangle size={20} />
                  <span style={{ fontSize: '0.9rem', fontWeight: 600 }}>General quality degradation detected from statistical anomaly profile.</span>
                </div>
              )
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
                {issues.map((iss, idx) => {
                  const sevStyle = getSeverityBadge(iss.severity);
                  const isUnclass = iss.type === 'unclassified';
                  return (
                    <div
                      key={idx}
                      style={{
                        padding: '0.85rem 1rem',
                        borderRadius: 'var(--radius-sm)',
                        background: 'rgba(255,255,255,0.03)',
                        border: '1px solid var(--border-color)',
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'space-between'
                      }}
                    >
                      <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
                        <div style={{
                          width: '8px',
                          height: '8px',
                          borderRadius: '50%',
                          background: sevStyle.color
                        }} />
                        <div>
                          <span style={{ textTransform: 'capitalize', fontWeight: 600, fontSize: '0.9rem' }}>
                            {isUnclass ? 'Unclassified Quality Degradation' : iss.type}
                          </span>
                          {isUnclass && (
                            <p style={{ fontSize: '0.72rem', color: 'var(--text-muted)', marginTop: '2px' }}>
                              Multi-feature statistical anomaly below discrete issue detection thresholds
                            </p>
                          )}
                        </div>
                      </div>

                      <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
                        <span style={{
                          padding: '2px 8px',
                          borderRadius: '4px',
                          background: sevStyle.bg,
                          color: sevStyle.color,
                          fontSize: '0.75rem',
                          fontWeight: 700,
                          textTransform: 'uppercase'
                        }}>
                          {iss.severity}
                        </span>
                        <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)', fontFamily: 'var(--font-mono)' }}>
                          {(iss.confidence * 100).toFixed(0)}% conf
                        </span>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          {/* Interpretable Image Stats Grid */}
          <div className="glass-panel" style={{ padding: '1.5rem' }}>
            <h3 style={{ fontSize: '1rem', fontWeight: 700, marginBottom: '1rem', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <BarChart3 size={18} color="var(--accent-primary)" />
              Extracted Image Statistics
            </h3>

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, 1fr)', gap: '0.75rem' }}>
              <div style={{ padding: '0.75rem', background: 'rgba(255,255,255,0.02)', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-color)' }}>
                <p style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Sharpness (Laplacian Var)</p>
                <p style={{ fontSize: '1.1rem', fontWeight: 700, color: 'var(--text-primary)', fontFamily: 'var(--font-mono)' }}>
                  {image_stats?.sharpness?.toFixed(1) ?? 'N/A'}
                </p>
              </div>

              <div style={{ padding: '0.75rem', background: 'rgba(255,255,255,0.02)', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-color)' }}>
                <p style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Mean Brightness (0-255)</p>
                <p style={{ fontSize: '1.1rem', fontWeight: 700, color: 'var(--text-primary)', fontFamily: 'var(--font-mono)' }}>
                  {image_stats?.mean_brightness?.toFixed(1) ?? 'N/A'}
                </p>
              </div>

              <div style={{ padding: '0.75rem', background: 'rgba(255,255,255,0.02)', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-color)' }}>
                <p style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Wavelet Noise Sigma</p>
                <p style={{ fontSize: '1.1rem', fontWeight: 700, color: 'var(--text-primary)', fontFamily: 'var(--font-mono)' }}>
                  {image_stats?.noise_estimate?.toFixed(4) ?? 'N/A'}
                </p>
              </div>

              <div style={{ padding: '0.75rem', background: 'rgba(255,255,255,0.02)', borderRadius: 'var(--radius-sm)', border: '1px solid var(--border-color)' }}>
                <p style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>RMS Contrast</p>
                <p style={{ fontSize: '1.1rem', fontWeight: 700, color: 'var(--text-primary)', fontFamily: 'var(--font-mono)' }}>
                  {image_stats?.contrast?.toFixed(3) ?? 'N/A'}
                </p>
              </div>
            </div>

            {/* Top Contributing Instance Features */}
            {explanation?.top_contributing_features && (
              <div style={{ marginTop: '1rem', paddingTop: '0.85rem', borderTop: '1px solid var(--border-color)' }}>
                <p style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginBottom: '0.5rem' }}>
                  Top Anomaly Drivers for this Instance:
                </p>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem' }}>
                  {explanation.top_contributing_features.map((feat, idx) => (
                    <span
                      key={idx}
                      style={{
                        padding: '3px 8px',
                        borderRadius: '4px',
                        background: 'rgba(99, 102, 241, 0.1)',
                        color: 'var(--accent-cyan)',
                        fontSize: '0.75rem',
                        fontFamily: 'var(--font-mono)',
                        border: '1px solid rgba(99, 102, 241, 0.2)'
                      }}
                    >
                      {feat}
                    </span>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
