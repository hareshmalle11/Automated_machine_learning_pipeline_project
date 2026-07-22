import React, { useState } from 'react';
import { useNavigate, Link } from 'react-router-dom';
import { useApp } from '../store/AppContext';
import { api } from '../api/client';
import { Cpu, Lock, Mail, RefreshCw, AlertCircle } from 'lucide-react';
import { motion } from 'framer-motion';

export const Login: React.FC = () => {
  const { setUser, fetchProjects } = useApp();
  const navigate = useNavigate();

  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState('');

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setErrorMsg('');

    const formData = new URLSearchParams();
    formData.append('username', email);
    formData.append('password', password);

    try {
      const res = await api.auth.login(formData);
      localStorage.setItem('token', res.data.access_token);
      
      // Fetch user profile
      const userRes = await api.auth.me();
      setUser(userRes.data);
      
      // Fetch projects
      await fetchProjects();
      
      navigate('/');
    } catch (err: any) {
      setErrorMsg(err.response?.data?.detail || 'Invalid email or password.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-[#09090b] flex flex-col items-center justify-center p-4">
      <motion.div 
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        className="w-full max-w-md bg-zinc-900/60 border border-zinc-800/80 rounded-2xl shadow-2xl p-8 backdrop-blur-md"
      >
        {/* Brand */}
        <div className="flex flex-col items-center mb-8">
          <div className="p-3.5 bg-indigo-600/10 border border-indigo-500/20 rounded-2xl mb-3 shadow-lg shadow-indigo-600/10">
            <Cpu className="text-indigo-400 w-8 h-8 animate-pulse" />
          </div>
          <h2 className="text-xl font-bold tracking-tight text-glow text-zinc-100">Welcome to AutoML Studio</h2>
          <p className="text-xs text-zinc-500 mt-1">Sign in to manage model optimization workflows.</p>
        </div>

        {errorMsg && (
          <div className="mb-5 p-3.5 bg-rose-500/10 border border-rose-550/20 rounded-xl text-xs text-rose-400 flex items-center gap-2">
            <AlertCircle className="w-4 h-4" /> {errorMsg}
          </div>
        )}

        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <label className="text-[10px] text-zinc-400 font-bold uppercase tracking-wider mb-1.5 block">Email address</label>
            <div className="relative">
              <Mail className="w-4 h-4 text-zinc-500 absolute left-3 top-3.5" />
              <input 
                type="email" 
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                className="w-full bg-zinc-950/80 border border-zinc-800/80 rounded-xl pl-10 pr-4 py-3 text-xs text-zinc-300 focus:border-indigo-500" 
                placeholder="developer@automl.ai"
                required
              />
            </div>
          </div>

          <div>
            <label className="text-[10px] text-zinc-400 font-bold uppercase tracking-wider mb-1.5 block">Password</label>
            <div className="relative">
              <Lock className="w-4 h-4 text-zinc-500 absolute left-3 top-3.5" />
              <input 
                type="password" 
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                className="w-full bg-zinc-950/80 border border-zinc-800/80 rounded-xl pl-10 pr-4 py-3 text-xs text-zinc-300 focus:border-indigo-500" 
                placeholder="••••••••••••"
                required
              />
            </div>
          </div>

          <button
            type="submit"
            disabled={loading}
            className="w-full flex items-center justify-center gap-2 py-3 bg-indigo-650 hover:bg-indigo-600 disabled:opacity-50 text-white rounded-xl text-xs font-bold tracking-wide shadow-lg shadow-indigo-600/25 transition-all cursor-pointer mt-6"
          >
            {loading ? <RefreshCw className="w-3.5 h-3.5 animate-spin" /> : null}
            {loading ? 'Authenticating...' : 'Sign In'}
          </button>
        </form>

        <p className="text-center text-xs text-zinc-500 mt-6">
          Don't have an account?{' '}
          <Link to="/register" className="text-indigo-400 hover:text-indigo-300 font-semibold">
            Create Account
          </Link>
        </p>
      </motion.div>
    </div>
  );
};
export default Login;
