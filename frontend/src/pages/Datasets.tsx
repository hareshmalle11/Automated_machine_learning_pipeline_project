import React, { useState, useEffect } from 'react';
import { useApp } from '../store/AppContext';
import { api } from '../api/client';
import { 
  Upload, Database, AlertCircle, Sparkles, 
  Eye, RefreshCw, BarChart2, Flame,
  FileSpreadsheet, ArrowRight
} from 'lucide-react';
import { useNavigate } from 'react-router-dom';

export const Datasets: React.FC = () => {
  const { currentProject, currentDataset, setCurrentDataset } = useApp();
  const navigate = useNavigate();

  const [projectDatasets, setProjectDatasets] = useState<any[]>([]);
  const [loadingDatasets, setLoadingDatasets] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState('');
  
  // Preview / Analysis State
  const [previewData, setPreviewData] = useState<any | null>(null);
  const [loadingPreview, setLoadingPreview] = useState(false);
  const [heatmapImage, setHeatmapImage] = useState<string | null>(null);
  const [loadingHeatmap, setLoadingHeatmap] = useState(false);

  // Column Plot state
  const [selectedPlotCol, setSelectedPlotCol] = useState('');
  const [plotType, setPlotType] = useState('histogram');
  const [plotImage, setPlotImage] = useState<string | null>(null);
  const [loadingPlot, setLoadingPlot] = useState(false);

  const fetchProjectDatasets = async () => {
    if (!currentProject) return;
    setLoadingDatasets(true);
    try {
      const res = await api.projects.get(currentProject.id);
      setProjectDatasets(res.data.datasets || []);
      
      // Auto select first dataset if none selected
      const datasets = res.data.datasets || [];
      if (datasets.length > 0 && !currentDataset) {
        setCurrentDataset(datasets[0]);
      }
    } catch (err) {
      console.error('Failed to load datasets:', err);
    } finally {
      setLoadingDatasets(false);
    }
  };

  useEffect(() => {
    fetchProjectDatasets();
  }, [currentProject]);

  // Load preview and plots when active dataset changes
  useEffect(() => {
    if (currentDataset) {
      loadDatasetData(currentDataset.id);
    } else {
      setPreviewData(null);
      setHeatmapImage(null);
      setPlotImage(null);
    }
  }, [currentDataset]);

  const loadDatasetData = async (datasetId: number) => {
    setLoadingPreview(true);
    setLoadingHeatmap(true);
    try {
      const prevRes = await api.datasets.getPreview(datasetId);
      setPreviewData(prevRes.data);

      const targetCol = JSON.parse(currentDataset.summary_json || '{}')?.recommendation?.target_column || undefined;
      const heatRes = await api.datasets.getHeatmap(datasetId, targetCol);
      setHeatmapImage(heatRes.data.heatmap_image);
      
      // Select first numeric column for plot by default
      const numericCols = JSON.parse(currentDataset.summary_json || '{}')?.column_types?.numeric || [];
      if (numericCols.length > 0) {
        setSelectedPlotCol(numericCols[0]);
      }
    } catch (err) {
      console.error('Failed to load dataset details:', err);
    } finally {
      setLoadingPreview(false);
      setLoadingHeatmap(false);
    }
  };

  // Fetch column plot
  useEffect(() => {
    const fetchPlot = async () => {
      if (!currentDataset || !selectedPlotCol) return;
      setLoadingPlot(true);
      try {
        const res = await api.datasets.getColumnPlot(currentDataset.id, selectedPlotCol, plotType);
        setPlotImage(res.data.plot_image);
      } catch (err) {
        console.error('Failed to load column plot:', err);
        setPlotImage(null);
      } finally {
        setLoadingPlot(false);
      }
    };
    fetchPlot();
  }, [selectedPlotCol, plotType, currentDataset]);

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files;
    if (!files || files.length === 0 || !currentProject) return;

    setUploading(true);
    setUploadError('');
    const formData = new FormData();
    formData.append('file', files[0]);
    formData.append('project_id', String(currentProject.id));

    try {
      const res = await api.datasets.upload(formData);
      setCurrentDataset(res.data);
      await fetchProjectDatasets();
    } catch (err: any) {
      setUploadError(err.response?.data?.detail || 'Failed to upload dataset.');
    } finally {
      setUploading(false);
    }
  };

  const getSummary = () => {
    if (!currentDataset) return null;
    try {
      return JSON.parse(currentDataset.summary_json);
    } catch (e) {
      return null;
    }
  };

  const summary = getSummary();

  if (!currentProject) {
    return (
      <div className="flex flex-col items-center justify-center min-h-[400px] border border-dashed border-zinc-800 rounded-xl p-8 bg-zinc-900/10">
        <AlertCircle className="w-10 h-10 text-indigo-400 mb-2 animate-bounce" />
        <h2 className="text-base font-bold text-glow">No Project Selected</h2>
        <p className="text-xs text-zinc-500 max-w-sm text-center mt-1">Please select or create a project workspace in the sidebar before uploading datasets.</p>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      
      {/* Top action header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h2 className="text-xl font-bold tracking-tight text-glow flex items-center gap-2">
            <Database className="w-5 h-5 text-indigo-400" /> Dataset Repository
          </h2>
          <p className="text-xs text-zinc-400 mt-0.5">Ingest, profile, and evaluate dataset health quality parameters before model building.</p>
        </div>
        
        {/* Upload Button */}
        <div className="relative">
          <input 
            type="file" 
            id="file-upload" 
            onChange={handleFileUpload} 
            className="hidden" 
            accept=".csv,.xlsx,.xls,.parquet"
            disabled={uploading}
          />
          <label 
            htmlFor="file-upload" 
            className={`flex items-center gap-2 px-4 py-2.5 bg-indigo-600 hover:bg-indigo-500 text-white rounded-lg text-xs font-semibold shadow-lg shadow-indigo-600/20 cursor-pointer transition-all ${
              uploading ? 'opacity-50 cursor-not-allowed' : ''
            }`}
          >
            {uploading ? <RefreshCw className="w-3.5 h-3.5 animate-spin" /> : <Upload className="w-3.5 h-3.5" />}
            {uploading ? 'Analyzing Data...' : 'Upload CSV / Excel'}
          </label>
        </div>
      </div>

      {uploadError && (
        <div className="p-3 bg-rose-500/10 border border-rose-500/20 rounded-lg text-xs text-rose-400 flex items-center gap-2">
          <AlertCircle className="w-4 h-4" /> {uploadError}
        </div>
      )}

      {/* Main Layout Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
        
        {/* Left Side: Uploaded datasets list */}
        <div className="lg:col-span-1 p-5 bg-zinc-900/40 border border-zinc-800/60 rounded-xl flex flex-col h-[500px]">
          <h3 className="text-xs font-bold text-zinc-300 uppercase tracking-wider mb-3">Project Files</h3>
          <div className="flex-1 overflow-y-auto space-y-2 pr-1">
            {projectDatasets.map((d) => (
              <button
                key={d.id}
                onClick={() => setCurrentDataset(d)}
                className={`w-full text-left p-3 rounded-lg border transition-all ${
                  currentDataset?.id === d.id
                    ? 'bg-indigo-600/10 border-indigo-500/30 text-indigo-400 shadow-sm'
                    : 'bg-zinc-950/40 border-zinc-850 hover:border-zinc-800 text-zinc-300'
                }`}
              >
                <div className="flex items-center gap-2">
                  <FileSpreadsheet className="w-4 h-4 shrink-0 text-indigo-400" />
                  <p className="text-xs font-semibold truncate leading-tight">{d.filename}</p>
                </div>
                <div className="flex items-center justify-between mt-2.5">
                  <span className="text-[9px] px-1.5 py-0.5 bg-zinc-900 border border-zinc-800 rounded font-medium text-zinc-500">
                    Health: {d.health_score}%
                  </span>
                  <span className="text-[9px] text-zinc-500">
                    {new Date(d.created_at).toLocaleDateString()}
                  </span>
                </div>
              </button>
            ))}
            {projectDatasets.length === 0 && !loadingDatasets && (
              <div className="flex flex-col items-center justify-center h-full text-xs text-zinc-500 text-center p-4">
                <AlertCircle className="w-6 h-6 mb-1 text-zinc-600" /> No files uploaded.
              </div>
            )}
          </div>
        </div>

        {/* Right Side: Profile & Inspection Details */}
        <div className="lg:col-span-3 space-y-6">
          
          {currentDataset && summary ? (
            <>
              {/* Profile Card Summary & Health Metric */}
              <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
                
                {/* Statistics Box */}
                <div className="p-5 bg-zinc-900/40 border border-zinc-800/60 rounded-xl flex flex-col justify-between">
                  <h4 className="text-xs font-bold text-zinc-300 uppercase tracking-wider mb-2 flex items-center gap-2">
                    <Database className="w-4 h-4 text-indigo-400" /> Stats Profile
                  </h4>
                  <div className="grid grid-cols-2 gap-4 mt-2">
                    <div>
                      <span className="text-[9px] text-zinc-500 font-bold uppercase">Rows Count</span>
                      <p className="text-base font-bold text-zinc-200">{summary.rows}</p>
                    </div>
                    <div>
                      <span className="text-[9px] text-zinc-500 font-bold uppercase">Columns Count</span>
                      <p className="text-base font-bold text-zinc-200">{summary.columns}</p>
                    </div>
                    <div>
                      <span className="text-[9px] text-zinc-500 font-bold uppercase">Duplicates</span>
                      <p className="text-base font-bold text-zinc-200">{summary.duplicates}</p>
                    </div>
                    <div>
                      <span className="text-[9px] text-zinc-500 font-bold uppercase">File size</span>
                      <p className="text-sm font-bold text-zinc-200">{(summary.memory_usage / 1024).toFixed(1)} KB</p>
                    </div>
                  </div>
                </div>

                {/* Health Score Box */}
                <div className="p-5 bg-zinc-900/40 border border-zinc-800/60 rounded-xl flex flex-col justify-between">
                  <h4 className="text-xs font-bold text-zinc-300 uppercase tracking-wider mb-2 flex items-center gap-2">
                    <Flame className="w-4 h-4 text-emerald-400" /> Health Index
                  </h4>
                  <div className="flex items-center gap-4 mt-2">
                    <div className="text-3xl font-black text-emerald-400 text-glow">{summary.health?.score}%</div>
                    <div>
                      <span className="text-[9px] text-zinc-500 font-bold uppercase">Assessment</span>
                      <p className="text-xs text-zinc-300 font-semibold">
                        {summary.health?.score >= 90 ? 'Excellent Quality' : summary.health?.score >= 70 ? 'Moderate Quality' : 'Needs Preprocessing'}
                      </p>
                    </div>
                  </div>
                </div>

                {/* AutoML Recommendation Box */}
                <div className="p-5 bg-zinc-900/40 border border-zinc-800/60 rounded-xl flex flex-col justify-between">
                  <h4 className="text-xs font-bold text-zinc-300 uppercase tracking-wider mb-2 flex items-center gap-2">
                    <Sparkles className="w-4 h-4 text-amber-400" /> AI Task Advice
                  </h4>
                  <div className="mt-2 space-y-1">
                    <div>
                      <span className="text-[9px] text-zinc-500 font-bold uppercase">Pipeline Suggested</span>
                      <p className="text-xs text-amber-400 font-bold uppercase">{summary.recommendation?.task}</p>
                    </div>
                    <div>
                      <span className="text-[9px] text-zinc-500 font-bold uppercase">Target Candidate</span>
                      <p className="text-xs text-zinc-200 truncate">{summary.recommendation?.target_column || 'None Detected'}</p>
                    </div>
                  </div>
                </div>
              </div>

              {/* Data Quality Warnings */}
              {summary.health?.warnings?.length > 0 && (
                <div className="p-5 bg-amber-500/5 border border-amber-500/20 rounded-xl">
                  <h4 className="text-xs font-bold text-amber-400 uppercase tracking-wider mb-3 flex items-center gap-1.5">
                    <AlertCircle className="w-4 h-4" /> Data Quality Alert Flags ({summary.health.warnings.length})
                  </h4>
                  <ul className="space-y-1.5 text-xs text-zinc-300">
                    {summary.health.warnings.map((warn: string, idx: number) => (
                      <li key={idx} className="flex items-start gap-1.5">
                        <span className="text-amber-500 font-bold leading-none select-none">•</span>
                        <span>{warn}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {/* Preview table */}
              <div className="p-5 bg-zinc-900/40 border border-zinc-800/60 rounded-xl">
                <h4 className="text-xs font-bold text-zinc-300 uppercase tracking-wider mb-4 flex items-center gap-2">
                  <Eye className="w-4 h-4 text-indigo-400" /> Structure Head Preview (Top 10 Rows)
                </h4>
                <div className="overflow-x-auto max-h-72 border border-zinc-850 rounded-lg">
                  {loadingPreview ? (
                    <div className="p-12 text-center text-xs text-zinc-500">Loading Preview...</div>
                  ) : previewData ? (
                    <table className="w-full text-xs text-left border-collapse">
                      <thead className="bg-zinc-900 text-zinc-400 uppercase tracking-wider sticky top-0 border-b border-zinc-800">
                        <tr>
                          {previewData.columns.map((col: string) => (
                            <th key={col} className="p-3 border-r border-zinc-800 font-semibold">{col}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-zinc-850 bg-zinc-950/20">
                        {previewData.data.slice(0, 10).map((row: any, rIdx: number) => (
                          <tr key={rIdx} className="hover:bg-zinc-900/30">
                            {previewData.columns.map((col: string) => (
                              <td key={col} className="p-3 border-r border-zinc-850 truncate max-w-[150px]">
                                {row[col] !== null ? String(row[col]) : <span className="text-zinc-650 italic">null</span>}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  ) : (
                    <div className="p-12 text-center text-xs text-zinc-500">No preview values available.</div>
                  )}
                </div>
              </div>

              {/* Heatmap Matrix & Distribution plots */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                
                {/* Heatmap Card */}
                <div className="p-5 bg-zinc-900/40 border border-zinc-800/60 rounded-xl flex flex-col">
                  <h4 className="text-xs font-bold text-zinc-300 uppercase tracking-wider mb-4 flex items-center gap-2">
                    <BarChart2 className="w-4 h-4 text-emerald-400" /> Feature Correlation Heatmap
                  </h4>
                  <div className="flex-1 min-h-[300px] border border-zinc-850 bg-zinc-950/40 rounded-lg flex items-center justify-center overflow-hidden">
                    {loadingHeatmap ? (
                      <div className="text-xs text-zinc-500">Generating Heatmap...</div>
                    ) : heatmapImage ? (
                      <img src={`data:image/png;base64,${heatmapImage}`} alt="Correlation Heatmap" className="max-w-full max-h-[320px] object-contain" />
                    ) : (
                      <div className="text-xs text-zinc-500 p-4 text-center">No heatmap data.</div>
                    )}
                  </div>
                </div>

                {/* Column distribution plot */}
                <div className="p-5 bg-zinc-900/40 border border-zinc-800/60 rounded-xl flex flex-col">
                  <h4 className="text-xs font-bold text-zinc-300 uppercase tracking-wider mb-4 flex items-center gap-2">
                    <BarChart2 className="w-4 h-4 text-amber-400" /> Feature Distributions
                  </h4>
                  <div className="flex items-center gap-3 mb-4">
                    <select
                      value={selectedPlotCol}
                      onChange={(e) => setSelectedPlotCol(e.target.value)}
                      className="flex-1 bg-zinc-950 border border-zinc-800 rounded-lg p-2 text-xs text-zinc-300"
                    >
                      <option value="">Select numeric column</option>
                      {(summary.column_types?.numeric || []).map((col: string) => (
                        <option key={col} value={col}>{col}</option>
                      ))}
                    </select>

                    <div className="flex rounded-lg border border-zinc-800 p-0.5 bg-zinc-950 shrink-0">
                      <button
                        onClick={() => setPlotType('histogram')}
                        className={`px-3 py-1.5 rounded text-[10px] font-semibold tracking-wider uppercase transition-all ${
                          plotType === 'histogram' ? 'bg-indigo-600 text-white shadow-sm' : 'text-zinc-400 hover:text-zinc-200'
                        }`}
                      >
                        Hist
                      </button>
                      <button
                        onClick={() => setPlotType('boxplot')}
                        className={`px-3 py-1.5 rounded text-[10px] font-semibold tracking-wider uppercase transition-all ${
                          plotType === 'boxplot' ? 'bg-indigo-600 text-white shadow-sm' : 'text-zinc-400 hover:text-zinc-200'
                        }`}
                      >
                        Box
                      </button>
                    </div>
                  </div>

                  <div className="flex-1 min-h-[250px] border border-zinc-850 bg-zinc-950/40 rounded-lg flex items-center justify-center overflow-hidden">
                    {loadingPlot ? (
                      <div className="text-xs text-zinc-500 animate-pulse">Rendering Chart...</div>
                    ) : plotImage ? (
                      <img src={`data:image/png;base64,${plotImage}`} alt="Column distribution plot" className="max-w-full max-h-[250px] object-contain" />
                    ) : (
                      <div className="text-xs text-zinc-500 p-4 text-center">Select a numerical feature to display distribution charts.</div>
                    )}
                  </div>
                </div>
              </div>

              {/* Proceed Button */}
              <div className="flex justify-end pt-4">
                <button
                  onClick={() => navigate('/preprocessing')}
                  className="flex items-center gap-2 px-6 py-3 bg-indigo-600 hover:bg-indigo-500 text-white rounded-lg text-sm font-semibold shadow-lg shadow-indigo-600/25 transition-all"
                >
                  Proceed to Preprocessing <ArrowRight className="w-4 h-4 animate-pulse" />
                </button>
              </div>
            </>
          ) : (
            <div className="flex flex-col items-center justify-center min-h-[400px] border border-dashed border-zinc-800 rounded-xl p-8 bg-zinc-900/10 text-center">
              <Database className="w-12 h-12 text-zinc-650 mb-3" />
              <h3 className="text-sm font-bold text-zinc-300">Select Dataset File</h3>
              <p className="text-xs text-zinc-500 max-w-sm mt-1">Upload a dataset or select an existing project file on the left sidebar to start profiling.</p>
            </div>
          )}

        </div>
      </div>

    </div>
  );
};
export default Datasets;
