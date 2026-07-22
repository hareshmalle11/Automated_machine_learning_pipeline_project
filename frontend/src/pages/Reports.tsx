import React, { useState, useEffect } from 'react';
import { useApp } from '../store/AppContext';
import { useTrainingJobs } from '../hooks/useAutoML';
import { api } from '../api/client';
import { 
  FileText, Download, RefreshCw, AlertCircle, 
  CheckCircle2, Info, FileTextIcon, Send
} from 'lucide-react';

export const Reports: React.FC = () => {
  const { currentProject } = useApp();

  // Load training runs
  const { data: jobs = [] } = useTrainingJobs(currentProject?.id);
  const completedJobs = jobs.filter((j: any) => j.status === 'completed');

  const [generatingId, setGeneratingId] = useState<number | null>(null);
  const [errorMsg, setErrorMsg] = useState('');
  const [successMsg, setSuccessMsg] = useState('');

  // Generated reports log
  const [reportsList, setReportsList] = useState<any[]>([]);
  const [loadingReports, setLoadingReports] = useState(false);

  const fetchReportsList = async () => {
    if (!currentProject) return;
    setLoadingReports(true);
    try {
      // For simplicity, retrieve through project detail which carries reports or query jobs
      const res = await api.projects.get(currentProject.id);
      // Compile reports list from all training jobs
      const compiled: any[] = [];
      res.data.training_jobs?.forEach((job: any) => {
        job.reports?.forEach((rep: any) => {
          compiled.push({
            id: rep.id,
            jobId: job.id,
            model_name: job.model_name,
            created_at: rep.created_at,
            filepath: rep.filepath
          });
        });
      });
      setReportsList(compiled.sort((a, b) => new Date(b.created_at).getTime() - new Date(a.created_at).getTime()));
    } catch (err) {
      console.error(err);
    } finally {
      setLoadingReports(false);
    }
  };

  useEffect(() => {
    fetchReportsList();
    setErrorMsg('');
    setSuccessMsg('');
  }, [currentProject]);

  const handleGenerateReport = async (jobId: number) => {
    setGeneratingId(jobId);
    setErrorMsg('');
    setSuccessMsg('');
    try {
      await api.reports.generate({ training_job_id: jobId });
      setSuccessMsg('PDF Report compiled and saved successfully!');
      await fetchReportsList();
    } catch (err: any) {
      setErrorMsg(err.response?.data?.detail || 'Report generation failed.');
    } finally {
      setGeneratingId(null);
    }
  };

  if (!currentProject) {
    return (
      <div className="flex flex-col items-center justify-center min-h-[400px] border border-dashed border-zinc-800 rounded-xl p-8 bg-zinc-900/10 text-center">
        <FileText className="w-10 h-10 text-indigo-400 mb-2" />
        <h2 className="text-base font-bold text-glow">No Project Selected</h2>
        <p className="text-xs text-zinc-500 max-w-sm mt-1">Please select or create a project workspace in the sidebar before generating reports.</p>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      
      {/* Header */}
      <div>
        <h2 className="text-xl font-bold tracking-tight text-glow flex items-center gap-2">
          <FileText className="w-5 h-5 text-indigo-400" /> Executive Analytics Reports
        </h2>
        <p className="text-xs text-zinc-400 mt-0.5">Generate, retrieve, and download comprehensive PDF performance dossiers.</p>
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

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        
        {/* Left 2 Cols: Completed runs to generate report from */}
        <div className="lg:col-span-2 space-y-6">
          <div className="p-6 bg-zinc-900/40 border border-zinc-800/60 rounded-xl space-y-4">
            <h3 className="text-xs font-bold text-zinc-300 uppercase tracking-wider border-b border-zinc-850 pb-2">
              Optimize Trial Runs
            </h3>

            <div className="space-y-3">
              {completedJobs.map((job: any) => (
                <div key={job.id} className="p-4 bg-zinc-950/40 border border-zinc-850 rounded-lg flex items-center justify-between gap-4">
                  <div className="truncate">
                    <p className="text-xs font-bold text-zinc-200 truncate">{job.model_name} (Run #{job.id})</p>
                    <span className="text-[10px] text-zinc-550 block mt-0.5">
                      Trained: {new Date(job.created_at).toLocaleString()}
                    </span>
                  </div>

                  <button
                    onClick={() => handleGenerateReport(job.id)}
                    disabled={generatingId === job.id}
                    className="flex items-center justify-center gap-1.5 px-4 py-2 bg-indigo-650 hover:bg-indigo-600 disabled:opacity-50 text-white rounded-lg text-xs font-semibold shadow-md transition-all cursor-pointer shrink-0"
                  >
                    {generatingId === job.id ? <RefreshCw className="w-3.5 h-3.5 animate-spin" /> : <Send className="w-3.5 h-3.5" />}
                    {generatingId === job.id ? 'Compiling PDF...' : 'Compile Report'}
                  </button>
                </div>
              ))}
              {completedJobs.length === 0 && (
                <div className="flex flex-col items-center justify-center p-8 text-center text-xs text-zinc-550">
                  <Info className="w-8 h-8 mb-2" /> No completed training runs available. Run optimization setup in Training tab first.
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Right Col: List of previously compiled reports */}
        <div className="space-y-6">
          <div className="p-6 bg-zinc-900/40 border border-zinc-800/60 rounded-xl flex flex-col h-[400px]">
            <h3 className="text-xs font-bold text-zinc-300 uppercase tracking-wider mb-4 border-b border-zinc-850 pb-2">
              Available Downloads
            </h3>

            <div className="flex-1 overflow-y-auto space-y-3 pr-1">
              {reportsList.map((rep) => (
                <div key={rep.id} className="p-3 bg-zinc-950/60 border border-zinc-850 rounded-lg flex items-center justify-between gap-3">
                  <div className="truncate">
                    <div className="flex items-center gap-1 text-xs text-zinc-300">
                      <FileTextIcon className="w-3.5 h-3.5 text-indigo-400 shrink-0" />
                      <span className="font-bold truncate">v{rep.id} {rep.model_name}</span>
                    </div>
                    <span className="text-[9px] text-zinc-500 block mt-0.5">
                      {new Date(rep.created_at).toLocaleString()}
                    </span>
                  </div>

                  <a
                    href={api.reports.getDownloadUrl(rep.id)}
                    className="p-2 bg-zinc-900 border border-zinc-800 hover:border-zinc-700 rounded-lg text-indigo-400 hover:text-indigo-300 transition-colors shrink-0"
                    title="Download Report File"
                  >
                    <Download className="w-4 h-4" />
                  </a>
                </div>
              ))}
              {reportsList.length === 0 && !loadingReports && (
                <div className="flex flex-col items-center justify-center h-full text-xs text-zinc-650 text-center p-4">
                  <FileText className="w-8 h-8 mb-2" /> No reports generated yet. Click 'Compile Report' to generate one.
                </div>
              )}
            </div>
          </div>
        </div>

      </div>

    </div>
  );
};
export default Reports;
