import './style.css';
export const metadata = { title: 'Local Coder', description: 'Your local coding workspace' };
export default function Layout({ children }) {
  return <html lang="en"><head><link rel="stylesheet" href="/editor/studio.css" /></head><body>{children}</body></html>;
}
