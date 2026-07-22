import React, { useState, useEffect } from 'react';
import { useApp } from '../store/AppContext';
import { api } from '../api/client';
import { 
  Binary, Award, AlertCircle, RefreshCw, BarChart3,
  ShieldCheck, Download, Sparkles
} from 'lucide-react';

export const Evaluation: React.FC = () => {
  const { currentProject, currentModel, setCurrentModel } = useApp();

  const [registryModels, setRegistryModels] = useState<any[]>([]);
  const [loadingModels, setLoadingModels] = useState(false);
  const [selectedDatasetId, setSelectedDatasetId] = useState<number | ''>('');
  const [projectDatasets, setProjectDatasets] = useState<any[]>([]);

  // Evaluation outputs
  const [evalLoading, setEvalLoading] = useState(false);
  const [evalResult, setEvalResult] = useState<any | null>(null);
  const [errorMsg, setErrorMsg] = useState('');

  // SHAP explanations outputs
  const [shapLoading, setShapLoading] = useState(false);
  const [shapResult, setShapResult] = useState<any | null>(null);

  // Custom single prediction
  const [customInputs, setCustomInputs] = useState<Dict<string, any>>({});
  const [customPredResult, setCustomPredResult] = useState<any | null>(null);
  const [customPredLoading, setCustomPredLoading] = useState(false);

  type Dict<K extends string, V> = { [key in K]: V };

  const fetchRegistry = async () => {
    if (!currentProject) return;
    setLoadingModels(true);
    try {
      const regRes = await api.models.listRegistry(currentProject.id);
      setRegistryModels(regRes.data);
      if (regRes.data.length > 0 && !currentModel) {
        setCurrentModel(regRes.data[0]);
      }

      const projRes = await api.projects.get(currentProject.id);
      setProjectDatasets(projRes.data.datasets || []);
      if (projRes.data.datasets?.length > 0) {
        setSelectedDatasetId(projRes.data.datasets[0].id);
      }
    } catch (err) {
      console.error(err);
    } finally {
      setLoadingModels(false);
    }
  };

  useEffect(() => {
    fetchRegistry();
    setEvalResult(null);
    setShapResult(null);
    setCustomPredResult(null);
  }, [currentProject]);

  useEffect(() => {
    if (currentModel) {
      setEvalResult(null);
      setShapResult(null);
      setCustomPredResult(null);
      // Auto initialize custom inputs keys
      try {
        const inputCols = currentModel.training_job?.dataset?.summary_json 
          ? JSON.parse(currentModel.training_job.dataset.summary_json).columns_detail
          : [];
        const initInputs: any = {};
        inputCols.forEach((col: any) => {
          if (col.type === 'numeric') {
            initInputs[col.name] = 0;
          } else {
            initInputs[col.name] = col.sample_values?.[0] || '';
          }
        });
        setCustomInputs(initInputs);
      } catch (e) {}
    }
  }, [currentModel]);

  const handleRunEvaluation = async () => {
    if (!currentModel || !selectedDatasetId) return;
    setEvalLoading(true);
    setErrorMsg('');
    try {
      const res = await api.evaluate.predict({
        model_id: currentModel.id,
        dataset_id: Number(selectedDatasetId)
      });
      setEvalResult(res.data);
      
      // Auto trigger SHAP insights in parallel
      handleRunSHAP();
    } catch (err: any) {
      setErrorMsg(err.response?.data?.detail || 'Evaluation failed.');
      setEvalResult(null);
    } finally {
      setEvalLoading(false);
    }
  };

  const handleRunSHAP = async () => {
    if (!currentModel || !selectedDatasetId) return;
    setShapLoading(true);
    try {
      const res = await api.evaluate.explain(currentModel.id, Number(selectedDatasetId));
      setShapResult(res.data);
    } catch (err) {
      console.error(err);
    } finally {
      setShapLoading(false);
    }
  };

  const handleCustomPredict = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!currentModel) return;
    setCustomPredLoading(true);
    try {
      const res = await api.evaluate.predictCustom({
        model_id: currentModel.id,
        input_data: customInputs
      });
      setCustomPredResult(res.data.prediction);
    } catch (err) {
      console.error(err);
    } finally {
      setCustomPredLoading(false);
    }
  };

  const getModelDtypeSchema = () => {
    if (!currentModel?.training_job?.dataset?.summary_json) return [];
    try {
      return JSON.parse(currentModel.training_job.dataset.summary_json).columns_detail || [];
    } catch (e) {
      return [];
    }
  };

  const columnsSchema = getModelDtypeSchema();

  if (!currentProject) {
    return (
      <div className="flex flex-col items-center justify-center min-h-[400px] border border-dashed border-zinc-800 rounded-xl p-8 bg-zinc-900/10 text-center">
        <Binary className="w-10 h-10 text-indigo-400 mb-2" />
        <h2 className="text-base font-bold text-glow">No Workspace Active</h2>
        <p className="text-xs text-zinc-500 max-w-sm mt-1">Please select or create a project workspace in the sidebar before inspecting model performance.</p>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      
      {/* Header */}
      <div>
        <h2 className="text-xl font-bold tracking-tight text-glow flex items-center gap-2">
          <Binary className="w-5 h-5 text-indigo-400" /> Evaluation & Explainable AI
        </h2>
        <p className="text-xs text-zinc-400 mt-0.5">Diagnose metric parameters, run validation datasets, and inspect SHAP feature values.</p>
      </div>

      {errorMsg && (
        <div className="p-3 bg-rose-500/10 border border-rose-500/20 rounded-lg text-xs text-rose-400 flex items-center gap-2">
          <AlertCircle className="w-4 h-4" /> {errorMsg}
        </div>
      )}

      {/* Main Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
        
        {/* Left Side: Registered Models Selector */}
        <div className="lg:col-span-1 p-5 bg-zinc-900/40 border border-zinc-800/60 rounded-xl flex flex-col h-[500px]">
          <h3 className="text-xs font-bold text-zinc-350 uppercase tracking-wider mb-3">Model Registry</h3>
          <div className="flex-1 overflow-y-auto space-y-2 pr-1">
            {registryModels.map((m) => (
              <button
                key={m.id}
                onClick={() => setCurrentModel(m)}
                className={`w-full text-left p-3 rounded-lg border transition-all ${
                  currentModel?.id === m.id
                    ? 'bg-indigo-600/10 border-indigo-500/30 text-indigo-400 shadow-sm'
                    : 'bg-zinc-950/40 border-zinc-850 hover:border-zinc-800 text-zinc-300'
                }`}
              >
                <div className="flex items-center gap-2">
                  <Award className="w-4 h-4 shrink-0 text-indigo-400" />
                  <p className="text-xs font-bold truncate leading-tight">{m.training_job?.model_name || 'SavedModel'}</p>
                </div>
                <div className="flex items-center justify-between mt-2.5">
                  <span className="text-[9px] px-1.5 py-0.5 bg-zinc-900 border border-zinc-800 rounded font-medium text-zinc-500">
                    Version v{m.version}
                  </span>
                  <a 
                    href={api.models.getDownloadUrl(m.id)}
                    className="p-1 bg-zinc-900 border border-zinc-800 hover:border-zinc-700 rounded text-zinc-400 hover:text-zinc-200 transition-colors"
                    title="Download Model Pickle"
                    onClick={(e) => e.stopPropagation()}
                  >
                    <Download className="w-3 h-3" />
                  </a>
                </div>
              </button>
            ))}
            {registryModels.length === 0 && !loadingModels && (
              <div className="flex flex-col items-center justify-center h-full text-xs text-zinc-500 text-center p-4">
                <AlertCircle className="w-6 h-6 mb-1 text-zinc-650" /> No models registered yet.
              </div>
            )}
          </div>
        </div>

        {/* Right Side: Evaluation details */}
        <div className="lg:col-span-3 space-y-6">
          
          {currentModel ? (
            <>
              {/* Dataset select & run validation bar */}
              <div className="p-4 bg-zinc-900/40 border border-zinc-800/60 rounded-xl flex flex-col sm:flex-row sm:items-center gap-4 justify-between">
                <div className="flex-1">
                  <span className="text-[10px] text-zinc-550 font-bold uppercase tracking-wider block mb-1.5">Select Validation Dataset</span>
                  <select
                    value={selectedDatasetId}
                    onChange={(e) => setSelectedDatasetId(e.target.value ? Number(e.target.value) : '')}
                    className="w-full bg-zinc-950 border border-zinc-800 rounded-lg p-2 text-xs text-zinc-350"
                  >
                    <option value="">Choose dataset</option>
                    {projectDatasets.map((d) => (
                      <option key={d.id} value={d.id}>{d.filename}</option>
                    ))}
                  </select>
                </div>
                <button
                  onClick={handleRunEvaluation}
                  disabled={evalLoading || !selectedDatasetId}
                  className="flex items-center justify-center gap-2 px-5 py-2.5 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white rounded-lg text-xs font-semibold shadow-lg shadow-indigo-600/25 transition-all cursor-pointer shrink-0"
                >
                  {evalLoading ? <RefreshCw className="w-4 h-4 animate-spin" /> : <ShieldCheck className="w-4 h-4" />}
                  {evalLoading ? 'Computing Metrics...' : 'Evaluate Performance'}
                </button>
              </div>

              {/* Evaluation Metrics Cards */}
              {evalResult?.metrics && (
                <div className="p-6 bg-zinc-900/40 border border-zinc-800/60 rounded-xl">
                  <h3 className="text-xs font-bold text-zinc-300 uppercase tracking-wider mb-4 border-b border-zinc-850 pb-2 flex items-center gap-2">
                    <BarChart3 className="w-4 h-4 text-emerald-400" /> Out-of-Sample Performance Summary
                  </h3>
                  
                  <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                    {Object.entries(evalResult.metrics).map(([key, val]: any) => {
                      if (typeof val === 'object') return null; // Skip non-primitive elements like curves/matrices
                      return (
                        <div key={key} className="p-3 bg-zinc-950/60 border border-zinc-850 rounded-lg text-center">
                          <span className="text-[9px] text-zinc-550 font-bold uppercase tracking-wider">{key}</span>
                          <p className="text-xl font-bold mt-1 text-zinc-200">{typeof val === 'number' ? val.toFixed(4) : String(val)}</p>
                        </div>
                      );
                    })}
                  </div>

                  {/* Confusion Matrix / PCA Plot */}
                  {(evalResult.confusion_matrix_image || evalResult.pca_cluster_image) && (
                    <div className="mt-6 flex flex-col items-center justify-center border-t border-zinc-850 pt-5">
                      <h4 className="text-xs font-bold text-zinc-350 uppercase tracking-wider mb-3">Visualization Chart</h4>
                      <div className="max-w-[450px] border border-zinc-800 bg-zinc-950/40 rounded-lg p-2 overflow-hidden flex items-center justify-center">
                        {evalResult.confusion_matrix_image ? (
                          <img src={`data:image/png;base64,${evalResult.confusion_matrix_image}`} alt="Confusion Matrix" className="max-h-80 object-contain" />
                        ) : (
                          <img src={`data:image/png;base64,${evalResult.pca_cluster_image}`} alt="PCA Clusters" className="max-h-80 object-contain" />
                        )}
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* Explainable AI (SHAP Global feature importances) */}
              {(shapResult || shapLoading) && (
                <div className="p-6 bg-zinc-900/40 border border-zinc-800/60 rounded-xl space-y-4">
                  <h3 className="text-xs font-bold text-zinc-300 uppercase tracking-wider border-b border-zinc-850 pb-2 flex items-center gap-1.5">
                    <Sparkles className="w-4 h-4 text-indigo-400" /> SHAP Feature Attribution Analysis
                  </h3>

                  {shapLoading ? (
                    <div className="p-8 text-center text-xs text-zinc-500 flex items-center justify-center gap-2">
                      <RefreshCw className="w-4 h-4 animate-spin text-indigo-500" /> Calculating SHAP Coalitions...
                    </div>
                  ) : (
                    <div className="space-y-2 max-h-64 overflow-y-auto pr-1">
                      {shapResult?.global_importance?.slice(0, 10).map((item: any, idx: number) => (
                        <div key={idx} className="space-y-1">
                          <div className="flex items-center justify-between text-xs text-zinc-300">
                            <span className="font-semibold">{item.feature}</span>
                            <span className="text-[10px] text-zinc-500">Weight: {item.importance.toFixed(5)}</span>
                          </div>
                          <div className="w-full bg-zinc-850 h-2 rounded-full overflow-hidden border border-zinc-800">
                            <div 
                              className="bg-indigo-500 h-full rounded-full" 
                              style={{ width: `${Math.min(100, item.importance * 1000)}%` }}
                            ></div>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              )}

              {/* Custom Input Predictions */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                
                {/* Form Inputs */}
                <div className="p-6 bg-zinc-900/40 border border-zinc-800/60 rounded-xl">
                  <h3 className="text-xs font-bold text-zinc-300 uppercase tracking-wider mb-4 border-b border-zinc-850 pb-2">
                    Custom Predictor Console
                  </h3>
                  <form onSubmit={handleCustomPredict} className="space-y-3.5 max-h-96 overflow-y-auto pr-1">
                    {columnsSchema.map((col: any) => {
                      // Skip target column if it is in schema
                      if (col.name === currentModel.training_job?.target_column) return null;
                      return (
                        <div key={col.name}>
                          <label className="text-[10px] text-zinc-400 font-semibold mb-1 block">{col.name}</label>
                          {col.type === 'numeric' ? (
                            <input
                              type="number"
                              step="any"
                              value={customInputs[col.name] ?? 0}
                              onChange={(e) => setCustomInputs({ ...customInputs, [col.name]: parseFloat(e.target.value) || 0 })}
                              className="w-full bg-zinc-950 border border-zinc-800 rounded-lg p-2 text-xs text-zinc-300"
                              required
                            />
                          ) : (
                            <select
                              value={customInputs[col.name] ?? ''}
                              onChange={(e) => setCustomInputs({ ...customInputs, [col.name]: e.target.value })}
                              className="w-full bg-zinc-950 border border-zinc-800 rounded-lg p-2 text-xs text-zinc-300"
                              required
                            >
                              <option value="">Select option</option>
                              {col.sample_values?.map((val: string) => (
                                <option key={val} value={val}>{val}</option>
                              ))}
                            </select>
                          )}
                        </div>
                      );
                    })}

                    <button
                      type="submit"
                      disabled={customPredLoading}
                      className="w-full flex items-center justify-center gap-2 py-2.5 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white rounded-lg text-xs font-semibold shadow-lg shadow-indigo-600/25 transition-all cursor-pointer mt-4"
                    >
                      {customPredLoading ? <RefreshCw className="w-3.5 h-3.5 animate-spin" /> : null}
                      {customPredLoading ? 'Running Inference...' : 'Evaluate Row'}
                    </button>
                  </form>
                </div>

                {/* Outputs Panel */}
                <div className="p-6 bg-zinc-900/40 border border-zinc-800/60 rounded-xl flex flex-col justify-between min-h-[300px]">
                  <div>
                    <h3 className="text-xs font-bold text-zinc-300 uppercase tracking-wider mb-2 border-b border-zinc-850 pb-2">
                      Inference Result
                    </h3>
                    <p className="text-xs text-zinc-550 mb-6">Runs forward-pass prediction values using active model pickles.</p>
                  </div>

                  <div className="flex flex-col items-center justify-center my-6 flex-1">
                    {customPredResult !== null ? (
                      <>
                        <div className="text-3xl font-black text-indigo-400 text-glow select-all">
                          {typeof customPredResult === 'number' ? customPredResult.toFixed(4) : String(customPredResult)}
                        </div>
                        <span className="text-[10px] text-zinc-500 font-bold uppercase tracking-wider mt-1.5">Predicted Class / Value</span>
                      </>
                    ) : (
                      <div className="text-xs text-zinc-650 text-center p-4">
                        Provide custom features and run row inference to calculate predictive output labels.
                      </div>
                    )}
                  </div>
                </div>

              </div>
            </>
          ) : (
            <div className="flex flex-col items-center justify-center min-h-[400px] border border-dashed border-zinc-800 rounded-xl p-8 bg-zinc-900/10 text-center">
              <Award className="w-12 h-12 text-zinc-650 mb-3 animate-pulse" />
              <h3 className="text-sm font-bold text-zinc-300">Select Model Artifact</h3>
              <p className="text-xs text-zinc-500 max-w-sm mt-1">Please select an optimized model file from the registry on the left sidebar to start diagnostics.</p>
            </div>
          )}

        </div>
      </div>

    </div>
  );
};
export default Evaluation;
