import './style.css';

export const metadata = { title: 'Local Coder', description: 'A coding agent that edits a repository and runs its tests on open-weight models.' };
export const viewport = { width: 'device-width', initialScale: 1, themeColor: [
  { media: '(prefers-color-scheme: light)', color: '#f8f7f2' }, { media: '(prefers-color-scheme: dark)', color: '#121311' }] };

// Apply a saved light or dark choice before the first paint. Monaco's stylesheet loads later, with the editor.
const THEME = "try{var t=localStorage.getItem('lc-theme');if(t==='light'||t==='dark')document.documentElement.setAttribute('data-theme',t)}catch(e){}";

export default function Layout({ children }) {
  return <html lang="en" suppressHydrationWarning><head><script dangerouslySetInnerHTML={{ __html: THEME }} /></head><body>{children}</body></html>;
}
