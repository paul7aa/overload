import AsyncStorage from "@react-native-async-storage/async-storage";
import { WorkoutRecord } from "./types";
import { SyncRequest, syncHistory as apiSyncHistory } from "./api/client";
import * as Crypto from 'expo-crypto';

export const HISTORY_KEY = "workout_history"
export const USER_ID_KEY = 'user_id';
let syncing = false;

// In-memory copy of the history as last read from or written to storage.
// Screens can render from it synchronously (no await) on their first render.
let historyCache: WorkoutRecord[] | null = null;

// Returns the cached non-deleted history, or null if storage hasn't been read yet.
export function peekActiveHistory(): WorkoutRecord[] | null {
    return historyCache ? historyCache.filter(r => r.deletedAt === null) : null;
}

export async function getUserId(): Promise<string> {
  const existing = await AsyncStorage.getItem(USER_ID_KEY);
  if (existing) return existing;
  const id = Crypto.randomUUID();
  await AsyncStorage.setItem(USER_ID_KEY, id);
  return id;
}
export function normalizeRecord(r: any): WorkoutRecord {
    return {
        ...r,
        syncedAt: r.syncedAt ?? null,
        updatedAt: r.updatedAt ?? r.completedAt,
        deletedAt: r.deletedAt ?? null
    };
}

export async function loadHistory() : Promise<WorkoutRecord[]>{
    const raw = await AsyncStorage.getItem(HISTORY_KEY);
    const history = raw ? JSON.parse(raw).map(normalizeRecord): [];
    historyCache = history;
    return history;
}

export async function loadActiveHistory() : Promise<WorkoutRecord[]>{
    const history = await loadHistory();
    return history.filter(r => r.deletedAt === null);
}

export async function writeHistory(history: WorkoutRecord[]) {
    await AsyncStorage.setItem(HISTORY_KEY, JSON.stringify(history));
    historyCache = history;
}

export async function syncHistory(){
    if (syncing) return;
    syncing = true;
    
    try{
        const history = await loadHistory();
        const needUpdate = history.filter(r => r.syncedAt === null || Date.parse(r.updatedAt) > Date.parse(r.syncedAt)) 
        if (needUpdate.length === 0) return;

        const req: SyncRequest = {
        user_id: await getUserId(),
        records: needUpdate.map(({ syncedAt, ...rest }) => rest),
        };
        const res = await apiSyncHistory(req);
        const sentAt = new Map(needUpdate.map(r=>[r.id, r.updatedAt]));
        const synced = new Set(res.synced_ids);

        const latest = await loadHistory();
        const next = latest.map(r=>
            synced.has(r.id) ? {...r, syncedAt: sentAt.get(r.id)!} : r
        );

        await writeHistory(next);

    } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        console.warn('[sync] failed:', message);
    }
    finally{
        syncing = false;
    }
}