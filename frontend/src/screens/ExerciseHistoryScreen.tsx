import { useEffect, useState } from 'react';
import { ScrollView, Text, View } from 'react-native';
import { NativeStackScreenProps } from '@react-navigation/native-stack';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import { RootStackParamList, WorkoutRecord } from '../types';
import { loadActiveHistory } from '../utils';

type Props = NativeStackScreenProps<RootStackParamList, 'ExerciseHistory'>;

// One past session of a single exercise: when it happened and the sets done.
type ExerciseSession = {
  recordId: string;
  completedAt: string;
  programName: string;
  sets: WorkoutRecord['exercises'][number]['sets'];
};

// Pulls every session of `exerciseName` out of the history, newest first.
function sessionsFor(history: WorkoutRecord[], exerciseName: string): ExerciseSession[] {
  const target = exerciseName.toLowerCase();
  return history
    .flatMap(r => r.exercises
      .filter(ex => ex.name.toLowerCase() === target && ex.sets.length > 0)
      .map(ex => ({ recordId: r.id, completedAt: r.completedAt, programName: r.programName, sets: ex.sets })))
    .sort((a, b) => Date.parse(b.completedAt) - Date.parse(a.completedAt));
}

export default function ExerciseHistoryScreen({ route }: Props) {
  const { exerciseName } = route.params;
  const { bottom } = useSafeAreaInsets();
  const [sessions, setSessions] = useState<ExerciseSession[] | null>(null);

  useEffect(() => {
    loadActiveHistory().then(history => setSessions(sessionsFor(history, exerciseName)));
  }, [exerciseName]);

  return (
    <View className="flex-1 bg-background">
      <View className="px-5 pt-6 pb-3 border-b border-border">
        <Text className="text-xl font-outfit-bold text-accent">{exerciseName}</Text>
        <Text className="text-13 font-outfit text-secondary">
          {sessions === null ? ' ' : `${sessions.length} past session${sessions.length === 1 ? '' : 's'}`}
        </Text>
      </View>

      <ScrollView contentContainerStyle={{ padding: 16, gap: 10, paddingBottom: bottom + 16 }}>
        {sessions?.length === 0 && (
          <Text className="text-sm font-outfit text-secondary text-center mt-6">
            No history for this exercise yet.
          </Text>
        )}
        {sessions?.map((s, i) => (
          <View key={`${s.recordId}-${i}`} className="bg-surface rounded-xl border border-border p-3.5 gap-1.5">
            <View className="flex-row justify-between items-center mb-0.5">
              <Text className="text-13 font-outfit text-primary font-semibold">
                {new Date(s.completedAt).toLocaleDateString('en-GB', { weekday: 'short', day: 'numeric', month: 'short' })}
              </Text>
              <Text className="text-11 font-outfit text-secondary">{s.programName}</Text>
            </View>
            {s.sets.map((set, si) => (
              <View key={si} className="flex-row items-center gap-2">
                <Text className="text-xs font-outfit text-secondary w-11">Set {si + 1}</Text>
                <Text className="text-xs font-outfit text-primary flex-1 text-center">{set.weight > 0 ? `${set.weight} kg` : 'BW'}</Text>
                <Text className="text-xs font-outfit text-primary flex-1 text-center">{set.reps} reps</Text>
                <Text className="text-xs font-outfit text-secondary flex-1 text-center">RPE {set.rpe}</Text>
              </View>
            ))}
          </View>
        ))}
      </ScrollView>
    </View>
  );
}
