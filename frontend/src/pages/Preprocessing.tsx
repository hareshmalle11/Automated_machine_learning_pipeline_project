import React, { useState, useEffect } from 'react';
import { useApp } from '../store/AppContext';
import { api } from '../api/client';
import { 
  SlidersHorizontal, Sparkles, AlertCircle, RefreshCw,
  Info, Cpu, ArrowRight, CheckCircle2
} from 'lucide-react';
import { useNavigate } from 'react-router-dom';

export const Preprocessing: React.FC = () => {
  const { currentProject, currentDataset, setCurrentDataset } = useApp();
  const navigate = useNavigate();

  // Selected Transform options
  const [nullMethod, setNullMethod] = useState('Fill with Mean');
  const [outlierMethod, setOutlierMethod] = useState('');
  const [encodingMethod, setEncodingMethod] = useState('One-Hot Encoding');
  const [scalingMethod, setScalingMethod] = useState('Standard');
  const [corrThreshold, setCorrThreshold] = useState(0.85);

  // Column selectors
  const [selectedDateCols] = useState<string[]>([]);
  const [selectedPolyCols, setSelectedPolyCols] = useState<string[]>([]);
  const [selectedLogCols, setSelectedLogCols] = useState<string[]>([]);
  const [selectedDropCols, setSelectedDropCols] = useState<string[]>([]);

  // AI recommendations state
  const [aiInsights, setAiInsights] = useState<any | null>(null);
  const [loadingAI, setLoadingAI] = useState(false);

  // Execution state
  const [preprocessing, setPreprocessing] = useState(false);
  const [errorMsg, setErrorMsg] = useState('');
  const [successMsg, setSuccessMsg] = useState('');

  const getSummary = () => {
    if (!currentDataset) return null;
    try {
      return JSON.parse(currentDataset.summary_json);
    } catch (e) {
      return null;
    }
  };

  const summary = getSummary();

  const fetchAIInsights = async () => {
    if (!currentDataset) return;
    setLoadingAI(true);
    try {
      const res = await api.ai.getDatasetInsights(currentDataset.id);
      setAiInsights(res.data);
      
      // Auto-configure options based on AI advice if available
      if (res.data?.score < 90) {
        setNullMethod('Fill with Median');
        setOutlierMethod('IQR');
      }
    } catch (err) {
      console.error('Failed to load AI Insights:', err);
    } finally {
      setLoadingAI(false);
    }
  };

  useEffect(() => {
    if (currentDataset) {
      fetchAIInsights();
      setErrorMsg('');
      setSuccessMsg('');
    }
  }, [currentDataset]);

  const handleApplyPreprocessing = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!currentDataset) return;

    setPreprocessing(true);
    setErrorMsg('');
    setSuccessMsg('');

    const payload = {
      dataset_id: currentDataset.id,
      null_method: nullMethod || null,
      outlier_method: outlierMethod || null,
      encoding_method: encodingMethod || null,
      scaling_method: scalingMethod || null,
      date_cols: selectedDateCols.length > 0 ? selectedDateCols : null,
      poly_cols: selectedPolyCols.length > 0 ? selectedPolyCols : null,
      poly_degree: 2,
      log_cols: selectedLogCols.length > 0 ? selectedLogCols : null,
      drop_cols: selectedDropCols.length > 0 ? selectedDropCols : null,
      target_column: summary?.recommendation?.target_column || null,
      correlation_threshold: corrThreshold || null
    };

    try {
      const res = await api.preprocessing.run(payload);
      setCurrentDataset(res.data);
      setSuccessMsg('Preprocessing pipeline completed successfully! New dataset registered.');
      // Auto redirect to training page
      setTimeout(() => {
        navigate('/training');
      }, 1500);
    } catch (err: any) {
      setErrorMsg(err.response?.data?.detail || 'Preprocessing execution failed.');
    } finally {
      setPreprocessing(false);
    }
  };

  const toggleSelect = (list: string[], setList: (l: string[]) => void, item: string) => {
    if (list.includes(item)) {
      setList(list.filter(x => x !== item));
    } else {
      setList([...list, item]);
    }
  };

  if (!currentProject || !currentDataset || !summary) {
    return (
      <div className="flex flex-col items-center justify-center min-h-[400px] border border-dashed border-zinc-800 rounded-xl p-8 bg-zinc-900/10 text-center">
        <SlidersHorizontal className="w-10 h-10 text-indigo-400 mb-2" />
        <h2 className="text-base font-bold text-glow">No Dataset Loaded</h2>
        <p className="text-xs text-zinc-500 max-w-sm mt-1">Please upload a dataset or select an active file in the Datasets tab before configuring preprocessing options.</p>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      
      {/* Header */}
      <div>
        <h2 className="text-xl font-bold tracking-tight text-glow flex items-center gap-2">
          <SlidersHorizontal className="w-5 h-5 text-indigo-400" /> Preprocessing Studio
        </h2>
        <p className="text-xs text-zinc-400 mt-0.5">Customize cleaning transforms, adjust thresholds, and extract engineered features.</p>
      </div>

      {errorMsg && (
        <div className="p-3 bg-rose-500/10 border border-rose-500/20 rounded-lg text-xs text-rose-400 flex items-center gap-2">
          <AlertCircle className="w-4 h-4" /> {errorMsg}
        </div>
      )}

      {successMsg && (
        <div className="p-3 bg-emerald-500/10 border border-emerald-500/20 rounded-lg text-xs text-emerald-400 flex items-center gap-2">
          <CheckCircle2 className="w-4 h-4" /> {successMsg}
        </div>
      )}

      {/* Main Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        
        {/* Left 2 Cols: Interactive Configuration Form */}
        <form onSubmit={handleApplyPreprocessing} className="lg:col-span-2 space-y-6">
          
          <div className="p-6 bg-zinc-900/40 border border-zinc-800/60 rounded-xl space-y-5">
            <h3 className="text-xs font-bold text-zinc-300 uppercase tracking-wider border-b border-zinc-850 pb-2">
              Pipeline Configurations
            </h3>

            {/* Imputation & Outliers Row */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div>
                <label className="text-xs text-zinc-400 font-medium mb-1.5 block">Null Imputation</label>
                <select
                  value={nullMethod}
                  onChange={(e) => setNullMethod(e.target.value)}
                  className="w-full bg-zinc-950 border border-zinc-800 rounded-lg p-2.5 text-xs text-zinc-300"
                >
                  <option value="Fill with Mean">Fill with Mean (Numeric)</option>
                  <option value="Fill with Median">Fill with Median (Numeric)</option>
                  <option value="Fill with Mode">Fill with Mode (All)</option>
                  <option value="Drop Rows">Drop Row records containing nulls</option>
                  <option value="Drop Columns">Drop Columns containing nulls</option>
                </select>
              </div>

              <div>
                <label className="text-xs text-zinc-400 font-medium mb-1.5 block">Outlier Removal</label>
                <select
                  value={outlierMethod}
                  onChange={(e) => setOutlierMethod(e.target.value)}
                  className="w-full bg-zinc-950 border border-zinc-800 rounded-lg p-2.5 text-xs text-zinc-300"
                >
                  <option value="">No outlier removal</option>
                  <option value="IQR">IQR (1.5x Interquartile range)</option>
                  <option value="Isolation Forest">Isolation Forest (Anomalies tree search)</option>
                </select>
              </div>
            </div>

            {/* Encoding & Scaling Row */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div>
                <label className="text-xs text-zinc-400 font-medium mb-1.5 block">Categorical Encoding</label>
                <select
                  value={encodingMethod}
                  onChange={(e) => setEncodingMethod(e.target.value)}
                  className="w-full bg-zinc-950 border border-zinc-800 rounded-lg p-2.5 text-xs text-zinc-300"
                >
                  <option value="One-Hot Encoding">One-Hot Encoding (Dummies matrix)</option>
                  <option value="Convert All into Numerical">Label Encoding (Ordinal codes)</option>
                  <option value="Remove Category">Remove all categorical columns</option>
                </select>
              </div>

              <div>
                <label className="text-xs text-zinc-400 font-medium mb-1.5 block">Feature Scaling</label>
                <select
                  value={scalingMethod}
                  onChange={(e) => setScalingMethod(e.target.value)}
                  className="w-full bg-zinc-950 border border-zinc-800 rounded-lg p-2.5 text-xs text-zinc-300"
                >
                  <option value="Standard">Standard Scaler (Zero mean, unit variance)</option>
                  <option value="MinMax">Min Max Scaler (0 to 1 range)</option>
                  <option value="Robust">Robust Scaler (Median & quantile scale)</option>
                  <option value="Normalize">Normalizer (Unit norm scaling)</option>
                  <option value="">Do not scale features</option>
                </select>
              </div>
            </div>

            {/* Correlation Drop Candidates */}
            <div>
              <div className="flex items-center justify-between mb-1.5">
                <label className="text-xs text-zinc-400 font-medium">Multicollinearity threshold</label>
                <span className="text-[10px] bg-zinc-900 border border-zinc-850 px-2 py-0.5 rounded font-bold text-indigo-400">
                  {corrThreshold ? `${corrThreshold * 100}%` : 'Disabled'}
                </span>
              </div>
              <input 
                type="range" 
                min={0.5} 
                max={0.99} 
                step={0.01}
                value={corrThreshold}
                onChange={(e) => setCorrThreshold(parseFloat(e.target.value))}
                className="w-full h-1 bg-zinc-850 rounded-lg appearance-none cursor-pointer accent-indigo-500"
              />
              <span className="text-[9px] text-zinc-550 block mt-1">Drops redundant highly correlated features to speed up training.</span>
            </div>
          </div>

          {/* Advanced Feature Engineering Panel */}
          <div className="p-6 bg-zinc-900/40 border border-zinc-800/60 rounded-xl space-y-5">
            <h3 className="text-xs font-bold text-zinc-300 uppercase tracking-wider border-b border-zinc-850 pb-2 flex items-center gap-1.5">
              <Cpu className="w-4 h-4 text-indigo-400" /> Advanced Feature Engineering
            </h3>

            {/* Polynomial Expansions Selection */}
            {summary.column_types?.numeric?.length > 0 && (
              <div>
                <label className="text-xs text-zinc-400 font-medium mb-1.5 block">Polynomial Features (Squares/Cubes)</label>
                <div className="flex flex-wrap gap-1.5 max-h-24 overflow-y-auto border border-zinc-850 p-2 bg-zinc-950/40 rounded-lg">
                  {summary.column_types.numeric.map((col: string) => (
                    <button
                      key={col}
                      type="button"
                      onClick={() => toggleSelect(selectedPolyCols, setSelectedPolyCols, col)}
                      className={`px-2 py-1 rounded text-[10px] font-semibold border transition-all ${
                        selectedPolyCols.includes(col)
                          ? 'bg-indigo-600 border-indigo-500 text-white shadow-sm'
                          : 'bg-zinc-900 border-zinc-850 text-zinc-450 hover:text-zinc-300'
                      }`}
                    >
                      {col}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {/* Log Transform Columns */}
            {summary.column_types?.numeric?.length > 0 && (
              <div>
                <label className="text-xs text-zinc-400 font-medium mb-1.5 block">Apply Log transform (Skewed features)</label>
                <div className="flex flex-wrap gap-1.5 max-h-24 overflow-y-auto border border-zinc-850 p-2 bg-zinc-950/40 rounded-lg">
                  {summary.column_types.numeric.map((col: string) => (
                    <button
                      key={col}
                      type="button"
                      onClick={() => toggleSelect(selectedLogCols, setSelectedLogCols, col)}
                      className={`px-2 py-1 rounded text-[10px] font-semibold border transition-all ${
                        selectedLogCols.includes(col)
                          ? 'bg-indigo-600 border-indigo-500 text-white shadow-sm'
                          : 'bg-zinc-900 border-zinc-850 text-zinc-450 hover:text-zinc-300'
                      }`}
                    >
                      {col}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {/* Drop Columns List */}
            <div>
              <label className="text-xs text-zinc-400 font-medium mb-1.5 block">Exclude Columns entirely (Drop list)</label>
              <div className="flex flex-wrap gap-1.5 max-h-24 overflow-y-auto border border-zinc-850 p-2 bg-zinc-950/40 rounded-lg">
                {summary.columns_detail?.map((c: any) => (
                  <button
                    key={c.name}
                    type="button"
                    onClick={() => toggleSelect(selectedDropCols, setSelectedDropCols, c.name)}
                    className={`px-2 py-1 rounded text-[10px] font-semibold border transition-all ${
                      selectedDropCols.includes(c.name)
                        ? 'bg-rose-900 border-rose-500 text-rose-200'
                        : 'bg-zinc-900 border-zinc-850 text-zinc-450 hover:text-zinc-300'
                    }`}
                  >
                    {c.name}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Trigger button */}
          <div className="flex justify-end">
            <button
              type="submit"
              disabled={preprocessing}
              className="flex items-center gap-2 px-6 py-3 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white text-sm font-semibold rounded-lg shadow-lg shadow-indigo-600/25 transition-all cursor-pointer"
            >
              {preprocessing ? <RefreshCw className="w-4 h-4 animate-spin" /> : null}
              {preprocessing ? 'Executing Pipeline...' : 'Apply Transformations'}
              {!preprocessing ? <ArrowRight className="w-4 h-4" /> : null}
            </button>
          </div>

        </form>

        {/* Right Col: AI Insights and stats advice */}
        <div className="space-y-6">
          
          {/* AI Insights Card */}
          <div className="p-6 bg-zinc-900/40 border border-zinc-800/60 rounded-xl relative overflow-hidden flex flex-col min-h-[300px]">
            <div className="absolute top-0 right-0 p-4 opacity-5">
              <Sparkles className="w-24 h-24 text-indigo-400" />
            </div>
            
            <h3 className="text-xs font-bold text-zinc-350 uppercase tracking-wider mb-4 flex items-center gap-2 border-b border-zinc-850 pb-2">
              <Sparkles className="w-4 h-4 text-indigo-400" /> AI Insights Advisor
            </h3>

            {loadingAI ? (
              <div className="flex-1 flex flex-col items-center justify-center text-center p-6">
                <RefreshCw className="w-8 h-8 text-indigo-400 animate-spin mb-2" />
                <p className="text-xs text-zinc-500">Querying Groq Engine...</p>
              </div>
            ) : aiInsights ? (
              <div className="space-y-4 flex-1 flex flex-col justify-between">
                <div>
                  <div className="flex items-center gap-3 mb-2.5">
                    <div className="text-2xl font-black text-indigo-400 text-glow">{aiInsights.score}%</div>
                    <div>
                      <span className="text-[9px] text-zinc-550 font-bold uppercase">Estimated Health</span>
                      <span className="text-[10px] text-zinc-450 block font-medium">Confidence: {aiInsights.confidence}</span>
                    </div>
                  </div>
                  <p className="text-xs text-zinc-300 leading-relaxed italic">"{aiInsights.summary}"</p>
                </div>

                <div className="space-y-3 pt-3 border-t border-zinc-850">
                  <div>
                    <span className="text-[9px] text-indigo-400 font-bold uppercase tracking-wider block mb-1">AI Recommendation Tips</span>
                    <ul className="text-[11px] text-zinc-400 space-y-1">
                      {aiInsights.recommendations?.slice(0, 3).map((rec: string, idx: number) => (
                        <li key={idx} className="flex items-start gap-1">
                          <span className="text-indigo-400 select-none">•</span>
                          <span>{rec}</span>
                        </li>
                      ))}
                    </ul>
                  </div>

                  <div>
                    <span className="text-[9px] text-rose-400 font-bold uppercase tracking-wider block mb-1">Warnings & Risks</span>
                    <ul className="text-[11px] text-zinc-400 space-y-1">
                      {aiInsights.warnings?.slice(0, 2).map((warn: string, idx: number) => (
                        <li key={idx} className="flex items-start gap-1 text-rose-300/80">
                          <span className="text-rose-400 select-none">•</span>
                          <span>{warn}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                </div>
              </div>
            ) : (
              <div className="flex-1 flex flex-col items-center justify-center text-center p-6 text-zinc-650">
                <Info className="w-8 h-8 mb-2" />
                <p className="text-xs">No AI insights generated yet.</p>
              </div>
            )}
          </div>
        </div>

      </div>

    </div>
  );
};
export default Preprocessing;
