import React, { useState, useEffect } from 'react';
import { useApp } from '../store/AppContext';
import { useTrainingJobs } from '../hooks/useAutoML';
import { api } from '../api/client';
import { 
  Cpu, Sliders, Play, RefreshCw, AlertCircle, 
  CheckCircle2, Clock, Award, ArrowRight
} from 'lucide-react';
import { useNavigate } from 'react-router-dom';

export const Training: React.FC = () => {
  const { currentProject, currentDataset, setCurrentModel } = useApp();
  const navigate = useNavigate();

  // Load training jobs
  const { data: jobs = [], refetch: refetchJobs } = useTrainingJobs(currentProject?.id);

  const [problemType, setProblemType] = useState('classification');
  const [targetColumn, setTargetColumn] = useState('');
  
  // Algorithms multi select state
  const [selectedAlgos, setSelectedAlgos] = useState<string[]>([]);
  
  // Tuning state
  const [runTuning, setRunTuning] = useState(false);
  const [tuningTrials, setTuningTrials] = useState(15);
  const [testSize, setTestSize] = useState(0.2);
  const [cvFolds, setCvFolds] = useState(5);

  // Triggering state
  const [submitting, setSubmitting] = useState(false);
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

  // Auto recommend settings based on dataset analysis
  useEffect(() => {
    if (summary) {
      const task = summary.recommendation?.task || 'classification';
      setProblemType(task);
      setTargetColumn(summary.recommendation?.target_column || '');
      
      // Auto select all relevant algorithms
      if (task === 'classification') {
        setSelectedAlgos(['LogisticRegression', 'RandomForestClassifier', 'XGBClassifier']);
      } else if (task === 'regression') {
        setSelectedAlgos(['LinearRegression', 'RandomForestRegressor', 'XGBRegressor']);
      } else {
        setSelectedAlgos(['KMeans', 'DBSCAN']);
      }
    }
    setErrorMsg('');
    setSuccessMsg('');
  }, [currentDataset]);

  const regressionAlgos = [
    'LinearRegression', 'Ridge', 'Lasso', 'SVR', 
    'KNeighborsRegressor', 'DecisionTreeRegressor', 
    'RandomForestRegressor', 'ExtraTreesRegressor',
    'XGBRegressor', 'LGBMRegressor', 'CatBoostRegressor'
  ];

  const classificationAlgos = [
    'LogisticRegression', 'SVC', 'KNeighborsClassifier', 
    'DecisionTreeClassifier', 'RandomForestClassifier', 
    'ExtraTreesClassifier', 'AdaBoostClassifier', 
    'GradientBoostingClassifier', 'XGBClassifier', 
    'LGBMClassifier', 'CatBoostClassifier'
  ];

  const clusteringAlgos = ['KMeans', 'DBSCAN', 'AgglomerativeClustering', 'GaussianMixture'];

  const getAlgosList = () => {
    if (problemType === 'regression') return regressionAlgos;
    if (problemType === 'classification') return classificationAlgos;
    return clusteringAlgos;
  };

  const handleAlgoToggle = (algo: string) => {
    if (selectedAlgos.includes(algo)) {
      setSelectedAlgos(selectedAlgos.filter(x => x !== algo));
    } else {
      setSelectedAlgos([...selectedAlgos, algo]);
    }
  };

  const handleTrainModels = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!currentDataset) return;
    if (selectedAlgos.length === 0) {
      setErrorMsg('Please select at least one algorithm.');
      return;
    }

    setSubmitting(true);
    setErrorMsg('');
    setSuccessMsg('');

    const payload = {
      dataset_id: currentDataset.id,
      model_names: selectedAlgos,
      problem_type: problemType,
      target_column: problemType !== 'clustering' ? targetColumn : null,
      cv_folds: cvFolds,
      test_size: testSize,
      run_tuning: runTuning,
      tuning_trials: tuningTrials
    };

    try {
      await api.models.train(payload);
      setSuccessMsg('Optimization trial run launched successfully in the background!');
      refetchJobs();
    } catch (err: any) {
      setErrorMsg(err.response?.data?.detail || 'Failed to start model training.');
    } finally {
      setSubmitting(false);
    }
  };

  const handleProceedToEval = async (job: any) => {
    // Query model registry to find model created by this job
    try {
      const regRes = await api.models.listRegistry(currentProject.id);
      const matchedModel = regRes.data.find((m: any) => m.training_job_id === job.id);
      if (matchedModel) {
        setCurrentModel(matchedModel);
        navigate('/evaluation');
      } else {
        setErrorMsg('Failed to find model artifact in registry. Please wait a second.');
      }
    } catch (err) {
      console.error(err);
    }
  };

  if (!currentDataset) {
    return (
      <div className="flex flex-col items-center justify-center min-h-[400px] border border-dashed border-zinc-800 rounded-xl p-8 bg-zinc-900/10 text-center">
        <Cpu className="w-10 h-10 text-indigo-400 mb-2 animate-bounce" />
        <h2 className="text-base font-bold text-glow">No Dataset Loaded</h2>
        <p className="text-xs text-zinc-500 max-w-sm mt-1">Please select or preprocess a dataset in the Datasets or Preprocessing tab to prepare features for model training.</p>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      
      {/* Header */}
      <div>
        <h2 className="text-xl font-bold tracking-tight text-glow flex items-center gap-2">
          <Cpu className="w-5 h-5 text-indigo-400" /> AutoML Training Center
        </h2>
        <p className="text-xs text-zinc-400 mt-0.5">Select pipeline configurations, toggle learning models, and initiate Optuna tuning runs.</p>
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

      {/* Grid Layout */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        
        {/* Left 2 Cols: Setup Form */}
        <form onSubmit={handleTrainModels} className="lg:col-span-2 space-y-6">
          
          <div className="p-6 bg-zinc-900/40 border border-zinc-800/60 rounded-xl space-y-5">
            <h3 className="text-xs font-bold text-zinc-350 uppercase tracking-wider border-b border-zinc-850 pb-2 flex items-center gap-1.5">
              <Sliders className="w-4 h-4 text-indigo-400" /> Training Setup Configuration
            </h3>

            {/* Task Type & Target Row */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div>
                <label className="text-xs text-zinc-400 font-medium mb-1.5 block">Learning Task Type</label>
                <select
                  value={problemType}
                  onChange={(e) => {
                    const task = e.target.value;
                    setProblemType(task);
                    setSelectedAlgos([]);
                  }}
                  className="w-full bg-zinc-950 border border-zinc-800 rounded-lg p-2.5 text-xs text-zinc-350"
                >
                  <option value="classification">Classification (Binary or Multiclass)</option>
                  <option value="regression">Regression (Continuous values)</option>
                  <option value="clustering">Clustering (Unsupervised labels)</option>
                </select>
              </div>

              {problemType !== 'clustering' && (
                <div>
                  <label className="text-xs text-zinc-400 font-medium mb-1.5 block">Target Column</label>
                  <select
                    value={targetColumn}
                    onChange={(e) => setTargetColumn(e.target.value)}
                    className="w-full bg-zinc-950 border border-zinc-800 rounded-lg p-2.5 text-xs text-zinc-350"
                    required
                  >
                    <option value="">Select Target Feature</option>
                    {summary.columns_detail?.map((c: any) => (
                      <option key={c.name} value={c.name}>{c.name}</option>
                    ))}
                  </select>
                </div>
              )}
            </div>

            {/* Parameters Grid */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 border-t border-zinc-850 pt-4">
              <div>
                <div className="flex items-center justify-between mb-1.5">
                  <label className="text-xs text-zinc-400 font-medium">Test Split Size</label>
                  <span className="text-[10px] text-zinc-400 font-bold">{testSize * 100}%</span>
                </div>
                <input 
                  type="range" 
                  min={0.1} 
                  max={0.4} 
                  step={0.05}
                  value={testSize}
                  onChange={(e) => setTestSize(parseFloat(e.target.value))}
                  className="w-full h-1 bg-zinc-850 rounded-lg appearance-none cursor-pointer accent-indigo-500"
                />
              </div>

              {problemType !== 'clustering' && (
                <div>
                  <label className="text-xs text-zinc-400 font-medium mb-1.5 block">Cross Validation Folds</label>
                  <select
                    value={cvFolds}
                    onChange={(e) => setCvFolds(Number(e.target.value))}
                    className="w-full bg-zinc-950 border border-zinc-800 rounded-lg p-2.5 text-xs text-zinc-350"
                  >
                    <option value={2}>2-Folds CV</option>
                    <option value={3}>3-Folds CV</option>
                    <option value={5}>5-Folds CV</option>
                    <option value={10}>10-Folds CV</option>
                  </select>
                </div>
              )}
            </div>

            {/* Optuna Hyperparameter Tuning Section */}
            <div className="border-t border-zinc-850 pt-4 space-y-3">
              <div className="flex items-center justify-between">
                <div>
                  <label className="text-xs text-zinc-350 font-bold">Hyperparameter Tuning (Optuna)</label>
                  <span className="text-[10px] text-zinc-500 block">Enables sequential trial search to find optimal hyperparameters.</span>
                </div>
                <input 
                  type="checkbox" 
                  checked={runTuning}
                  onChange={(e) => setRunTuning(e.target.checked)}
                  className="w-4 h-4 accent-indigo-600 rounded bg-zinc-950 border-zinc-800"
                />
              </div>

              {runTuning && (
                <div className="p-3 bg-indigo-500/5 border border-indigo-500/10 rounded-lg flex items-center justify-between gap-4">
                  <span className="text-xs text-zinc-400 font-medium">Optuna Trials Limit</span>
                  <input 
                    type="number" 
                    min={5} 
                    max={50}
                    value={tuningTrials}
                    onChange={(e) => setTuningTrials(Number(e.target.value))}
                    className="w-20 bg-zinc-950 border border-zinc-800 rounded-lg p-1.5 text-center text-xs font-bold text-indigo-400"
                  />
                </div>
              )}
            </div>
          </div>

          {/* Model Algorithm Checkboxes */}
          <div className="p-6 bg-zinc-900/40 border border-zinc-800/60 rounded-xl space-y-4">
            <h3 className="text-xs font-bold text-zinc-300 uppercase tracking-wider border-b border-zinc-850 pb-2">
              Select Algorithms to Compare
            </h3>
            <div className="grid grid-cols-2 md:grid-cols-3 gap-3">
              {getAlgosList().map((algo) => (
                <button
                  key={algo}
                  type="button"
                  onClick={() => handleAlgoToggle(algo)}
                  className={`p-3 rounded-lg border text-left text-xs font-semibold transition-all ${
                    selectedAlgos.includes(algo)
                      ? 'bg-indigo-600/10 border-indigo-500 text-indigo-400'
                      : 'bg-zinc-950/40 border-zinc-850 hover:border-zinc-800 text-zinc-400'
                  }`}
                >
                  {algo}
                </button>
              ))}
            </div>
          </div>

          {/* Submit Trigger */}
          <div className="flex justify-end">
            <button
              type="submit"
              disabled={submitting}
              className="flex items-center gap-2 px-6 py-3 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white text-sm font-semibold rounded-lg shadow-lg shadow-indigo-600/25 transition-all cursor-pointer"
            >
              {submitting ? <RefreshCw className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
              {submitting ? 'Spawning Worker Threads...' : 'Launch Training Job'}
            </button>
          </div>

        </form>

        {/* Right Col: Active Jobs & Recent Results */}
        <div className="space-y-6">
          
          {/* Active / Recent Jobs Timeline */}
          <div className="p-6 bg-zinc-900/40 border border-zinc-800/60 rounded-xl flex flex-col h-[520px]">
            <h3 className="text-xs font-bold text-zinc-300 uppercase tracking-wider mb-4 border-b border-zinc-850 pb-2">
              Training Run History
            </h3>
            <div className="flex-1 overflow-y-auto space-y-3 pr-1">
              {jobs.map((job: any) => (
                <div key={job.id} className="p-3 bg-zinc-950/60 border border-zinc-850 rounded-lg space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="text-[10px] text-zinc-550 font-bold uppercase">Job #{job.id}</span>
                    <span className={`text-[9px] px-2 py-0.5 rounded font-bold uppercase border ${
                      job.status === 'completed' ? 'bg-emerald-500/10 border-emerald-500/20 text-emerald-400' :
                      job.status === 'failed' ? 'bg-rose-500/10 border-rose-500/20 text-rose-400' :
                      'bg-indigo-500/10 border-indigo-500/20 text-indigo-400 animate-pulse'
                    }`}>
                      {job.status}
                    </span>
                  </div>
                  
                  {job.model_name && (
                    <div className="flex items-center gap-1.5 text-xs text-zinc-300">
                      <Award className="w-4 h-4 text-amber-400 shrink-0" />
                      <span className="font-bold truncate">{job.model_name} (Winner)</span>
                    </div>
                  )}

                  {job.duration && (
                    <div className="flex items-center gap-1.5 text-[10px] text-zinc-500">
                      <Clock className="w-3.5 h-3.5" />
                      <span>Runtime: {job.duration.toFixed(2)}s</span>
                    </div>
                  )}

                  {job.status === 'completed' && (
                    <button
                      onClick={() => handleProceedToEval(job)}
                      className="w-full flex items-center justify-center gap-1 py-1.5 bg-zinc-900 border border-zinc-800 hover:border-zinc-700 rounded-md text-[10px] font-semibold text-indigo-400 hover:text-indigo-300 transition-colors mt-1 cursor-pointer"
                    >
                      Evaluate model <ArrowRight className="w-3 h-3" />
                    </button>
                  )}
                </div>
              ))}
              {jobs.length === 0 && (
                <div className="flex flex-col items-center justify-center h-full text-xs text-zinc-650 text-center p-4">
                  <Cpu className="w-8 h-8 mb-2" /> Launch a training job on the left to see progress here.
                </div>
              )}
            </div>
          </div>

        </div>

      </div>

    </div>
  );
};
export default Training;
