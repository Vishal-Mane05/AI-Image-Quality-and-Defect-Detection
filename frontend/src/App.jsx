import React, { useState } from 'react';
import Navbar from './components/Navbar';
import UploadZone from './components/UploadZone';
import AnalysisView from './components/AnalysisView';
import HistoryView from './components/HistoryView';
import { Loader2 } from 'lucide-react';

export default function App() {
  const [activeTab, setActiveTab] = useState('analyze');
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [analysisResult, setAnalysisResult] = useState(null);
  const [isLoading, setIsLoading] = useState(false);
  const [errorMessage, setErrorMessage] = useState(null);

  const handleImageSelect = async (file) => {
    setSelectedFile(file);
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    setErrorMessage(null);
    setAnalysisResult(null);

    // Run upload & inference
    setIsLoading(true);
    const formData = new FormData();
    formData.append('file', file);

    try {
      const res = await fetch('/api/analyze', {
        method: 'POST',
        body: formData
      });

      if (!res.ok) {
        let errText = `HTTP Error ${res.status}`;
        try {
          const errJson = await res.json();
          errText = errJson.detail || errText;
        } catch (e) {}
        throw new Error(errText);
      }

      const data = await res.json();
      setAnalysisResult(data);
    } catch (err) {
      setErrorMessage(err.message || 'Image quality analysis failed');
    } finally {
      setIsLoading(false);
    }
  };

  const handleSelectHistoryItem = async (analysisId) => {
    setIsLoading(true);
    setErrorMessage(null);
    try {
      const res = await fetch(`/api/analyses/${analysisId}`);
      if (!res.ok) {
        throw new Error(`Failed to load analysis (HTTP ${res.status})`);
      }
      const data = await res.json();
      setAnalysisResult(data);
      setPreviewUrl(null); // Will fallback to Grad-CAM overlay or stored image
      setActiveTab('analyze');
    } catch (err) {
      alert(`Error: ${err.message}`);
    } finally {
      setIsLoading(false);
    }
  };

  const handleReset = () => {
    setSelectedFile(null);
    setPreviewUrl(null);
    setAnalysisResult(null);
    setErrorMessage(null);
  };

  return (
    <div style={{ minHeight: '100vh', display: 'flex', flexDirection: 'column' }}>
      <Navbar activeTab={activeTab} setActiveTab={setActiveTab} />

      <main className="container app-main" style={{ flex: 1 }}>
        {activeTab === 'analyze' && (
          <div>
            {!analysisResult && (
              <div style={{ maxWidth: '780px', margin: '0 auto' }}>
                <div style={{ textAlign: 'center', marginBottom: '2rem' }}>
                  <h2 style={{ fontSize: '2rem', fontWeight: 800, letterSpacing: '-0.03em', marginBottom: '0.5rem' }}>
                    Automated Visual Quality & Anomaly Assessment
                  </h2>
                  <p style={{ color: 'var(--text-secondary)', fontSize: '1rem' }}>
                    Upload any image to compute sharpness, exposure, noise, compression artifacts, and localized deep learning defect detections.
                  </p>
                </div>

                <UploadZone
                  onImageSelect={handleImageSelect}
                  isLoading={isLoading}
                  error={errorMessage}
                />

                {isLoading && (
                  <div className="glass-panel" style={{ marginTop: '1.5rem', padding: '2rem', textAlign: 'center' }}>
                    <Loader2 size={36} color="var(--accent-primary)" className="animate-spin" style={{ display: 'inline-block', marginBottom: '1rem' }} />
                    <h3 style={{ fontSize: '1.1rem', fontWeight: 600 }}>Analyzing Image Quality & Defect Localization...</h3>
                    <p style={{ fontSize: '0.85rem', color: 'var(--text-muted)', marginTop: '0.35rem' }}>
                      Running 17-feature statistical classical extractors + MobileNetV2 Grad-CAM visual defect inference.
                    </p>
                  </div>
                )}
              </div>
            )}

            {analysisResult && (
              <AnalysisView
                data={analysisResult}
                previewUrl={previewUrl}
                onReset={handleReset}
              />
            )}
          </div>
        )}

        {activeTab === 'history' && (
          <HistoryView onSelectAnalysis={handleSelectHistoryItem} />
        )}
      </main>

      <footer style={{
        borderTop: '1px solid var(--border-color)',
        padding: '1.5rem 0',
        textAlign: 'center',
        color: 'var(--text-muted)',
        fontSize: '0.8rem'
      }}>
        <div className="container">
          AI Image Quality & Defect Detection — Powered by Hybrid Classical & Deep Learning Pipeline
        </div>
      </footer>
    </div>
  );
}
