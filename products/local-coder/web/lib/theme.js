import { useEffect, useState } from 'react';
import { loadPref, savePref } from './store';

// 'system' follows the operating system; 'light' and 'dark' set data-theme on <html> (see the script in layout.jsx).
export function useTheme() {
  const [pref, setPref] = useState('system'), [dark, setDark] = useState(false);
  useEffect(() => { setPref(loadPref('lc-theme', 'system')); }, []);
  useEffect(() => {
    const media = matchMedia('(prefers-color-scheme: dark)');
    const update = () => setDark(pref === 'dark' || (pref === 'system' && media.matches));
    if (pref === 'system') document.documentElement.removeAttribute('data-theme');
    else document.documentElement.setAttribute('data-theme', pref);
    update(); media.addEventListener('change', update);
    return () => media.removeEventListener('change', update);
  }, [pref]);
  const cycle = () => setPref(p => {
    const next = { system: 'light', light: 'dark', dark: 'system' }[p] || 'system';
    savePref('lc-theme', next === 'system' ? '' : next);
    return next;
  });
  return { pref, dark, cycle };
}
