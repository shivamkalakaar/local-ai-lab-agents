import './tokens.css';
import './style.css';

export const metadata = {
  title: 'Legal RAG | Local AI Lab',
  description: 'Search legal documents and inspect the sentences cited in an answer.',
};

export default function Layout({ children }) {
  return <html lang="en"><body>{children}</body></html>;
}
