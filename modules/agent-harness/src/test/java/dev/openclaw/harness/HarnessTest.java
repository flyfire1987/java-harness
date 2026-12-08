package dev.openclaw.harness;

import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

/**
 * JUnit 包装层：把 HarnessChecks 里每个 check 变成一个 @Test。
 * 这样 mvn test 能跑，同时零依赖的 java -cp out HarnessChecks 也能跑。
 */
class HarnessTest {

    @Test void toolLoopReturnsText()          { HarnessChecks.testToolLoop(); }
    @Test void unknownToolIsReported()        { HarnessChecks.testUnknownTool(); }
    @Test void permissionDeniesAndFeedsBack() { HarnessChecks.testPermissionDenies(); }
    @Test void toolExceptionIsCaught()         { HarnessChecks.testToolExceptionIsCaught(); }
    @Test void toolTimeoutIsInterrupted()      { HarnessChecks.testTimeout(); }
    @Test void memoryKeepsSystemAndRecent()    { HarnessChecks.testMemoryKeepsSystemAndRecent(); }
    @Test void memorySummarizesOldMessages()   { HarnessChecks.testMemorySummarizes(); }
    @Test void sharedStateVisibleToTools()     { HarnessChecks.testSharedStateAcrossTurns(); }
    @Test void maxTurnsStopsLoop()             { HarnessChecks.testMaxTurnsStops(); }
    @Test void pathTraversalBlocked()          { HarnessChecks.testPathTraversalBlocked(); }
    @Test void writeFileRefusesOverwrite()     { HarnessChecks.testWriteFileRefusesOverwrite(); }
}
