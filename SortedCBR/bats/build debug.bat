@echo off
:: Script para compilar desde Developer Command Prompt, para usar, abrir la consola de developer de VS, cambiar a esta carpeta y lanzar el bat

:: Opción de configuración: Debug 
set CONFIG=Debug

echo Compilando la solucion en modo %CONFIG%...
MSBuild "..\SortedCBR.sln" /p:Configuration=%CONFIG% /m

echo Compilacion finalizada.

