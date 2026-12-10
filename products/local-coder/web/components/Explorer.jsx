import { useState } from 'react';
import { ChevronDown, ChevronRight, FileCode2, FileText, Folder, FolderOpen, Braces } from 'lucide-react';
export function FileIcon({ path }) {
  const ext = path.split('.').pop();
  const Icon = ['md','txt'].includes(ext) ? FileText : ['json','toml','yaml'].includes(ext) ? Braces : FileCode2;
  return <Icon size={15} className={'fileIcon ext-' + ext} />;
}
function nodes(files) {
  const root = new Map();
  for (const path of files) {
    let level = root, prefix = '';
    for (const name of path.split('/')) {
      prefix = prefix ? prefix + '/' + name : name;
      if (!level.has(name)) level.set(name, {name,path:prefix,children:new Map()});
      level = level.get(name).children;
    }
  }
  return root;
}
export default function Explorer({files, changes, selected, open}) {
  const [closed, setClosed] = useState({});
  function branch(map, depth) {
    return [...map.values()].sort((a,b) => Number(!!b.children.size)-Number(!!a.children.size) || a.name.localeCompare(b.name)).map(n => {
      const folder = !!n.children.size, expanded = !closed[n.path], badge = changes[n.path];
      return <div key={n.path}><button type="button" className={'treeRow ' + (selected === n.path ? 'selected' : '')}
        style={{paddingLeft:12+depth*14}} title={n.path} aria-expanded={folder ? expanded : undefined}
        onClick={() => folder ? setClosed(s => ({...s,[n.path]:!s[n.path]})) : open(n.path, badge === 'D')}>
        {folder ? <>{expanded ? <ChevronDown size={12}/> : <ChevronRight size={12}/>}
          {expanded ? <FolderOpen size={15}/> : <Folder size={15}/>}</> : <><i/><FileIcon path={n.path}/></>}
        <span>{n.name}</span>{badge && <b className={'badge ' + badge}>{badge}</b>}</button>
        {folder && expanded && branch(n.children, depth+1)}</div>;
    });
  }
  return <div className="tree" data-testid="file-tree">{branch(nodes(files),0)}</div>;
}
