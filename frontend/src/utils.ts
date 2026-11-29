import AsyncStorage from "@react-native-async-storage/async-storage";
import { WorkoutRecord } from "./types";

export const HISTORY_KEY = "workout_history"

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
    return history;
}

export async function loadActiveHistory() : Promise<WorkoutRecord[]>{
    const history = await loadHistory();
    return history.filter(r => r.deletedAt === null);
}

export async function writeHistory(history: WorkoutRecord[]) {
    await AsyncStorage.setItem(HISTORY_KEY, JSON.stringify(history));
}