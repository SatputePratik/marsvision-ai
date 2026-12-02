const BASE=process.env.NEXT_PUBLIC_API_URL||'http://localhost:8000';
export async function api<T>(path:string,init?:RequestInit):Promise<T>{const r=await fetch(BASE+path,init);if(!r.ok)throw new Error(await r.text());return r.json()}
export type Result={model:string;simulated:boolean;classes:string[];pixel_counts:Record<string,number>;original:string;mask:string;overlay:string};
