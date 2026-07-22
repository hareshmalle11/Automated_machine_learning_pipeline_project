import React from 'react';
import { useApp } from '../store/AppContext';
import { useDashboardStats } from '../hooks/useAutoML';
import { Folder, Database, Cpu, FileText, Activity, Clock, Server } from 'lucide-react';
import { 
  ResponsiveContainer, BarChart, Bar, XAxis, YAxis, 
  Tooltip, Cell
} from 'recharts';

export const Dashboard: React.FC = () => {
  const { projects, currentProject, setCurrentProject } = useApp();
  
  // Fetch stats if user has a token
  const { data: stats, isLoading } = useDashboardStats(!!localStorage.getItem('token'));

  const formatBytes = (bytes: number) => {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB', 'GB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
  };

  const statItems = [
    { name: 'Total Projects', value: stats?.total_projects ?? 0, icon: Folder, color: 'text-indigo-400', bg: 'bg-indigo-500/10 border-indigo-550/20' },
    { name: 'Datasets Ingested', value: stats?.total_datasets ?? 0, icon: Database, color: 'text-emerald-400', bg: 'bg-emerald-500/10 border-emerald-550/20' },
    { name: 'AutoML Models', value: stats?.total_models ?? 0, icon: Cpu, color: 'text-amber-400', bg: 'bg-amber-500/10 border-amber-550/20' },
    { name: 'Optimization Jobs', value: stats?.total_jobs ?? 0, icon: FileText, color: 'text-rose-400', bg: 'bg-rose-500/10 border-rose-550/20' },
  ];

  // Colors for charts
  const COLORS = ['#6366f1', '#10b981', '#f59e0b', '#ef4444', '#3b82f6'];

  if (isLoading) {
    return (
      <div className="flex flex-col gap-6 animate-pulse">
        <div className="h-28 bg-zinc-900 border border-zinc-800 rounded-xl"></div>
        <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
          {[1,2,3,4].map(i => <div key={i} className="h-24 bg-zinc-900 border border-zinc-800 rounded-xl"></div>)}
        </div>
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          <div className="h-80 bg-zinc-900 border border-zinc-800 rounded-xl lg:col-span-2"></div>
          <div className="h-80 bg-zinc-900 border border-zinc-800 rounded-xl"></div>
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      
      {/* Welcome Banner */}
      <div className="p-6 bg-zinc-900/60 border border-zinc-800/80 rounded-xl flex flex-col md:flex-row justify-between items-start md:items-center gap-4">
        <div>
          <h2 className="text-xl font-bold text-glow">Welcome back, Developer</h2>
          <p className="text-xs text-zinc-400 mt-0.5">AutoML Studio is ready. Switch projects or ingest datasets to start optimization trials.</p>
        </div>
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-2 px-3 py-1.5 bg-zinc-950 border border-zinc-850 rounded-lg text-xs">
            <Server className="w-3.5 h-3.5 text-emerald-400" />
            <span className="text-zinc-300 font-medium">FastAPI Engine: Active</span>
          </div>
        </div>
      </div>

      {/* Stats KPI grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-4 gap-4">
        {statItems.map((item) => {
          const Icon = item.icon;
          return (
            <div key={item.name} className={`p-4 border rounded-xl flex items-center justify-between ${item.bg}`}>
              <div>
                <span className="text-[10px] text-zinc-500 font-bold uppercase tracking-wider">{item.name}</span>
                <p className="text-2xl font-bold mt-1 text-zinc-100">{item.value}</p>
              </div>
              <div className={`p-2 bg-zinc-950/60 rounded-lg border border-zinc-800 ${item.color}`}>
                <Icon className="w-5 h-5" />
              </div>
            </div>
          );
        })}
      </div>

      {/* Charts Section */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        
        {/* Recent Jobs Graph */}
        <div className="lg:col-span-2 p-6 bg-zinc-900/40 border border-zinc-800/60 rounded-xl flex flex-col">
          <div className="flex items-center justify-between mb-4">
            <h3 className="text-sm font-bold flex items-center gap-2 text-zinc-200">
              <Clock className="w-4 h-4 text-indigo-400" /> Recent Optimizations Runtime (sec)
            </h3>
          </div>
          <div className="flex-1 min-h-[220px]">
            {stats?.recent_jobs && stats.recent_jobs.length > 0 ? (
              <ResponsiveContainer width="100%" height={220}>
                <BarChart data={stats.recent_jobs}>
                  <XAxis dataKey="model_name" stroke="#52525b" fontSize={10} tickLine={false} />
                  <YAxis stroke="#52525b" fontSize={10} tickLine={false} />
                  <Tooltip 
                    contentStyle={{ backgroundColor: '#18181b', borderColor: '#27272a', borderRadius: '8px' }}
                    labelStyle={{ color: '#fafafa', fontSize: 11 }}
                    itemStyle={{ color: '#818cf8', fontSize: 11 }}
                  />
                  <Bar dataKey="duration" fill="#4f46e5" radius={[4, 4, 0, 0]}>
                    {stats.recent_jobs.map((_: any, index: number) => (
                      <Cell key={`cell-${index}`} fill={COLORS[index % COLORS.length]} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <div className="flex items-center justify-center h-full text-xs text-zinc-500">
                No optimization jobs found. Train a model to see statistics.
              </div>
            )}
          </div>
        </div>

        {/* Storage utilization */}
        <div className="p-6 bg-zinc-900/40 border border-zinc-800/60 rounded-xl flex flex-col justify-between">
          <div>
            <h3 className="text-sm font-bold flex items-center gap-2 text-zinc-200 mb-2">
              <Server className="w-4 h-4 text-emerald-400" /> Platform Storage
            </h3>
            <p className="text-xs text-zinc-400 mb-4">Cached models, Parquet datasets, evaluation figures, and PDF report bundles.</p>
          </div>
          
          <div className="flex flex-col items-center justify-center my-2">
            <p className="text-2xl font-black text-glow text-zinc-100">{formatBytes(stats?.storage_used_bytes ?? 0)}</p>
            <span className="text-[10px] text-zinc-500 font-semibold uppercase mt-1">Total Disk Consumption</span>
          </div>

          <div className="w-full bg-zinc-850 h-2 rounded-full overflow-hidden border border-zinc-800">
            <div className="bg-emerald-500 h-full rounded-full w-[12%] animate-pulse"></div>
          </div>
          <p className="text-[10px] text-zinc-500 mt-2 text-center">Auto-purging enabled. Temp cache cleared every 7 days.</p>
        </div>
      </div>

      {/* Activity Logs & Projects Section */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        
        {/* Active Projects List */}
        <div className="p-6 bg-zinc-900/40 border border-zinc-800/60 rounded-xl flex flex-col h-80">
          <h3 className="text-sm font-bold flex items-center gap-2 text-zinc-200 mb-4">
            <Folder className="w-4 h-4 text-indigo-400" /> Available Workspaces ({projects.length})
          </h3>
          <div className="flex-1 overflow-y-auto space-y-2 pr-1">
            {projects.map((p) => (
              <button
                key={p.id}
                onClick={() => setCurrentProject(p)}
                className={`w-full flex items-center justify-between p-3 rounded-lg border text-left transition-all ${
                  currentProject?.id === p.id 
                    ? 'bg-indigo-600/10 border-indigo-500/30 text-indigo-400 shadow-sm' 
                    : 'bg-zinc-950/40 border-zinc-850 hover:border-zinc-800 text-zinc-300'
                }`}
              >
                <div className="truncate pr-4">
                  <p className="text-xs font-semibold truncate leading-tight">{p.name}</p>
                  <span className="text-[9px] text-zinc-500 truncate block mt-0.5">{p.description || 'No description provided.'}</span>
                </div>
                <div className="text-[9px] text-zinc-500 font-medium shrink-0">
                  {new Date(p.created_at).toLocaleDateString()}
                </div>
              </button>
            ))}
            {projects.length === 0 && (
              <div className="flex items-center justify-center h-full text-xs text-zinc-500">
                No projects created yet. Create one in the sidebar.
              </div>
            )}
          </div>
        </div>

        {/* Activity logs */}
        <div className="p-6 bg-zinc-900/40 border border-zinc-800/60 rounded-xl flex flex-col h-80">
          <h3 className="text-sm font-bold flex items-center gap-2 text-zinc-200 mb-4">
            <Activity className="w-4 h-4 text-amber-400" /> Platform Activity Timeline
          </h3>
          <div className="flex-1 overflow-y-auto space-y-3 pr-1">
            {stats?.recent_activities && stats.recent_activities.length > 0 ? (
              stats.recent_activities.map((act: any, idx: number) => (
                <div key={idx} className="flex gap-3 text-xs">
                  <div className="w-1.5 h-1.5 rounded-full bg-indigo-500 mt-1.5 shrink-0 animate-ping"></div>
                  <div>
                    <p className="text-zinc-300 leading-tight">{act.message}</p>
                    <span className="text-[9px] text-zinc-500">{new Date(act.timestamp).toLocaleTimeString()}</span>
                  </div>
                </div>
              ))
            ) : (
              <div className="flex items-center justify-center h-full text-xs text-zinc-500">
                No recent activity logged. Upload a dataset to begin.
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
export default Dashboard;
